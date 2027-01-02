/*
 * _fastclone.c —— 用 C 实现的「局面深拷贝」（对应 ai/env.py 里的纯 Python clone_game）。
 *
 * 为什么是 C：cProfile 显示自博弈训练 60% 以上的时间花在 strong 对手前瞻搜索的
 * clone_game 上（每局几百次克隆 × 每次几百张牌的 Python 对象图重建）。
 * 克隆本身没有任何数值计算，全是属性读写与容器拷贝，GPU 帮不上忙，C 直接操作
 * CPython 对象字典是最合适的加速方式（比 Python 版快 10~20 倍）。
 *
 * 用法（见 ai/env.py）：_fastclone.clone(game, Card, Team, Shield, Effect) -> 新 Game
 * 不复制 rng / ui / controllers，由 Python 侧补齐（与 clone_game 语义一致）。
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdarg.h>
#include <math.h>
#include <stdio.h>

/* ---- interned 属性名 ---- */
static PyObject *k_uid, *k_key, *k_name, *k_elem, *k_path, *k_stars, *k_energy, *k_mem,
    *k_basic_used, *k_skill_used, *k_extra_basic, *k_extra_basic_bonus, *k_cooldowns,
    *k_action_count, *k_alive,
    *k_eid, *k_data, *k_duration, *k_source_uid, *k_source_team, *k_av_left, *k_extra,
    *k_amount, *k_turns_left,
    *k_tid, *k_is_player, *k_hand, *k_shields, *k_effects, *k_av, *k_sp, *k_hand_limit,
    *k_extra_turns, *k_turn_skills, *k_turn_basics, *k_turn_damage, *k_stolen_this_turn,
    *k_limbo, *k_limbo_return, *k_no_discard, *k_used_auto_skill, *k_aura_applied, *k_duel,
    *k_extra_turn_flag, *k_turn_index, *k_strange_energy, *k_gamble_k,
    *k_teams, *k_deck, *k_discard_pile, *k_current_team, *k_extra_ready, *k_winner,
    *k_controllers, *k_turn_hooks, *k_human_tids, *k_log, *k_dict, *k_copy,
    *s_uid, *s_tid;

static PyObject *Card_t, *Team_t, *Shield_t, *Effect_t;

static PyObject *empty_tuple;
static PyObject *alive_enemies_impl(PyObject *game, PyObject *team);
static PyObject *taunt_source_impl(PyObject *game, PyObject *team);
static PyObject *apply_aura_impl(PyObject *game, PyObject *team, PyObject *card);
static int hit_check_impl(PyObject *game, PyObject *ctx, PyObject *target, PyObject *meta, int *out);
static PyObject *add_effect_impl(PyObject *game, PyObject *team, PyObject *key, PyObject *data, PyObject *duration, PyObject *source_uid, PyObject *source_team);
static PyObject *apply_packet_impl(PyObject *game, PyObject *ctx, PyObject *tgt, PyObject *m_obj, PyObject *n_obj, PyObject *k_obj, int pierce);
static PyObject *am_impl_code_impl(PyObject *assets, PyObject *impl);

static PyObject *
new_inst(PyObject *cls)
{
    PyTypeObject *tp = (PyTypeObject *)cls;
    if (!empty_tuple) {
        empty_tuple = PyTuple_New(0);
        if (!empty_tuple)
            return NULL;
    }
    return tp->tp_new(tp, empty_tuple, NULL);
}

static PyObject *
inst_dict(PyObject *o)
{
    PyObject *d = PyObject_GenericGetDict(o, NULL);
    return d; /* new ref */
}

/* 读属性：走 __dict__ 直接取，最快；取不到再退回普通 getattr */
static PyObject *
g(PyObject *o, PyObject *k)
{
    PyObject *d = PyObject_GenericGetDict(o, NULL);
    if (d) {
        PyObject *v = PyDict_GetItemWithError(d, k);
        Py_DECREF(d);
        if (v) {
            Py_INCREF(v);
            return v;
        }
        if (PyErr_Occurred())
            return NULL;
    }
    return PyObject_GetAttr(o, k);
}

static int
sp(PyObject *d, PyObject *k, PyObject *v)
{
    return PyDict_SetItem(d, k, v);
}

/* 把 src 的 k 属性取出来放到 dst_dict 的 k 下（必要时对值做变换） */
static int
copy_attr(PyObject *dst_dict, PyObject *src, PyObject *k)
{
    PyObject *v = g(src, k);
    if (!v)
        return -1;
    int r = PyDict_SetItem(dst_dict, k, v);
    Py_DECREF(v);
    return r;
}

/* 克隆效果实例：Effect(eid,key,data,duration,source_uid,source_team,av_left, dict(extra)) */
static PyObject *
clone_effect(PyObject *e)
{
    PyObject *ne = new_inst(Effect_t);
    if (!ne)
        return NULL;
    PyObject *d = inst_dict(ne);
    if (!d) {
        Py_DECREF(ne);
        return NULL;
    }
    PyObject *extra = g(e, k_extra);
    PyObject *extra_c = PyDict_Check(extra) ? PyDict_Copy(extra) : (Py_XNewRef(extra));
    Py_DECREF(extra);
    if (!extra_c) {
        Py_DECREF(d);
        Py_DECREF(ne);
        return NULL;
    }
    int bad = 0;
    bad |= copy_attr(d, e, k_eid);
    bad |= copy_attr(d, e, k_key);
    bad |= copy_attr(d, e, k_data);
    bad |= copy_attr(d, e, k_duration);
    bad |= copy_attr(d, e, k_source_uid);
    bad |= copy_attr(d, e, k_source_team);
    bad |= copy_attr(d, e, k_av_left);
    bad |= sp(d, k_extra, extra_c);
    Py_DECREF(extra_c);
    Py_DECREF(d);
    if (bad) {
        Py_DECREF(ne);
        return NULL;
    }
    return ne;
}

static PyObject *
clone_shield(PyObject *s)
{
    PyObject *ns = new_inst(Shield_t);
    if (!ns)
        return NULL;
    PyObject *d = inst_dict(ns);
    if (!d) {
        Py_DECREF(ns);
        return NULL;
    }
    int bad = 0;
    bad |= copy_attr(d, s, k_amount);
    bad |= copy_attr(d, s, k_source_uid);
    bad |= copy_attr(d, s, k_turns_left);
    Py_DECREF(d);
    if (bad) {
        Py_DECREF(ns);
        return NULL;
    }
    return ns;
}

/* 克隆单张牌（uid 去重表 card_map：dict[int -> Card]） */
static PyObject *
clone_card(PyObject *c, PyObject *card_map)
{
    PyObject *uid = g(c, k_uid);
    if (!uid)
        return NULL;
    PyObject *hit = PyDict_GetItemWithError(card_map, uid);
    if (hit) {
        Py_DECREF(uid);
        Py_INCREF(hit);
        return hit;
    }
    PyObject *nc = new_inst(Card_t);
    if (!nc) {
        Py_DECREF(uid);
        return NULL;
    }
    PyObject *d = inst_dict(nc);
    if (!d) {
        Py_DECREF(uid);
        Py_DECREF(nc);
        return NULL;
    }
    int bad = 0;
    bad |= sp(d, k_uid, uid);
    bad |= copy_attr(d, c, k_key);
    bad |= copy_attr(d, c, k_name);
    bad |= copy_attr(d, c, k_elem);
    bad |= copy_attr(d, c, k_path);
    bad |= copy_attr(d, c, k_stars);
    bad |= copy_attr(d, c, k_energy);
    PyObject *mem = g(c, k_mem);
    if (!mem || !PyList_Check(mem)) {
        Py_XDECREF(mem);
        bad = -1;
    } else {
        PyObject *mem2 = PyList_GetSlice(mem, 0, PyList_GET_SIZE(mem));
        Py_DECREF(mem);
        if (!mem2)
            bad = -1;
        else {
            bad |= sp(d, k_mem, mem2);
            Py_DECREF(mem2);
        }
    }
    bad |= copy_attr(d, c, k_basic_used);
    bad |= copy_attr(d, c, k_skill_used);
    bad |= copy_attr(d, c, k_extra_basic);
    bad |= copy_attr(d, c, k_extra_basic_bonus);
    PyObject *cd = g(c, k_cooldowns);
    if (!cd || !PyDict_Check(cd)) {
        Py_XDECREF(cd);
        bad = -1;
    } else {
        PyObject *cd2 = PyDict_Copy(cd);
        Py_DECREF(cd);
        if (!cd2)
            bad = -1;
        else {
            bad |= sp(d, k_cooldowns, cd2);
            Py_DECREF(cd2);
        }
    }
    bad |= copy_attr(d, c, k_action_count);
    bad |= copy_attr(d, c, k_alive);
    Py_DECREF(d);
    if (bad || PyDict_SetItem(card_map, uid, nc) < 0) {
        Py_DECREF(uid);
        Py_DECREF(nc);
        return NULL;
    }
    Py_DECREF(uid);
    return nc;
}

/* 克隆牌列表，保持顺序与重复引用 */
static PyObject *
clone_card_list(PyObject *lst, PyObject *card_map)
{
    if (!PyList_Check(lst)) {
        PyErr_SetString(PyExc_TypeError, "card list expected");
        return NULL;
    }
    Py_ssize_t n = PyList_GET_SIZE(lst);
    PyObject *out = PyList_New(n);
    if (!out)
        return NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *nc = clone_card(PyList_GET_ITEM(lst, i), card_map);
        if (!nc) {
            Py_DECREF(out);
            return NULL;
        }
        PyList_SET_ITEM(out, i, nc); /* steals */
    }
    return out;
}

static PyObject *
clone_shield_list(PyObject *lst)
{
    if (!PyList_Check(lst)) {
        PyErr_SetString(PyExc_TypeError, "shield list expected");
        return NULL;
    }
    Py_ssize_t n = PyList_GET_SIZE(lst);
    PyObject *out = PyList_New(n);
    if (!out)
        return NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *ns = clone_shield(PyList_GET_ITEM(lst, i));
        if (!ns) {
            Py_DECREF(out);
            return NULL;
        }
        PyList_SET_ITEM(out, i, ns);
    }
    return out;
}

static PyObject *
clone_effect_list(PyObject *lst)
{
    if (!PyList_Check(lst)) {
        PyErr_SetString(PyExc_TypeError, "effect list expected");
        return NULL;
    }
    Py_ssize_t n = PyList_GET_SIZE(lst);
    PyObject *out = PyList_New(n);
    if (!out)
        return NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *ne = clone_effect(PyList_GET_ITEM(lst, i));
        if (!ne) {
            Py_DECREF(out);
            return NULL;
        }
        PyList_SET_ITEM(out, i, ne);
    }
    return out;
}

/* 取属性并做类型/拷贝处理：以下宏简化错误累积 */
#define GET_OR_FAIL(dst, src, key)                                  \
    do {                                                            \
        PyObject *_v = g((src), (key));                             \
        if (!_v) {                                                  \
            bad = -1;                                               \
            goto done;                                              \
        }                                                           \
        (dst) = _v;                                                 \
    } while (0)

static PyObject *
clone_team(PyObject *t, PyObject *card_map)
{
    PyObject *nt = new_inst(Team_t);
    PyObject *d = NULL;
    PyObject *v = NULL;
    int bad = 0;
    if (!nt)
        return NULL;
    d = inst_dict(nt);
    if (!d)
        goto fail;

    bad |= copy_attr(d, t, k_tid);
    bad |= copy_attr(d, t, k_name);
    bad |= copy_attr(d, t, k_is_player);

#define COPY_PLAIN(key)                                             \
    do {                                                            \
        if (bad)                                    \
            goto done;                                              \
        bad |= copy_attr(d, t, (key));                              \
    } while (0)

    COPY_PLAIN(k_tid);
    COPY_PLAIN(k_name);
    COPY_PLAIN(k_is_player);

    { /* hand */
        GET_OR_FAIL(v, t, k_hand);
        PyObject *c = clone_card_list(v, card_map);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_hand, c);
        Py_DECREF(c);
    }
    { /* shields */
        GET_OR_FAIL(v, t, k_shields);
        PyObject *c = clone_shield_list(v);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_shields, c);
        Py_DECREF(c);
    }
    { /* effects */
        GET_OR_FAIL(v, t, k_effects);
        PyObject *c = clone_effect_list(v);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_effects, c);
        Py_DECREF(c);
    }
    COPY_PLAIN(k_av);
    COPY_PLAIN(k_sp);
    COPY_PLAIN(k_hand_limit);
    COPY_PLAIN(k_extra_turns);
    COPY_PLAIN(k_alive);
    COPY_PLAIN(k_turn_skills);
    COPY_PLAIN(k_turn_basics);
    COPY_PLAIN(k_turn_damage);
    { /* stolen_this_turn: list(...) 浅拷贝 */
        GET_OR_FAIL(v, t, k_stolen_this_turn);
        PyObject *c = PyList_Check(v) ? PyList_GetSlice(v, 0, PyList_GET_SIZE(v)) : PySequence_List(v);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_stolen_this_turn, c);
        Py_DECREF(c);
    }
    { /* limbo */
        GET_OR_FAIL(v, t, k_limbo);
        PyObject *c = clone_card_list(v, card_map);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_limbo, c);
        Py_DECREF(c);
    }
    { /* limbo_return */
        GET_OR_FAIL(v, t, k_limbo_return);
        PyObject *c = clone_card_list(v, card_map);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_limbo_return, c);
        Py_DECREF(c);
    }
    COPY_PLAIN(k_no_discard);
    { /* used_auto_skill: set(t.used_auto_skill) */
        GET_OR_FAIL(v, t, k_used_auto_skill);
        PyObject *c = PySet_Check(v) ? PySet_New(v) : PySet_New(v);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_used_auto_skill, c);
        Py_DECREF(c);
    }
    { /* aura_applied */
        GET_OR_FAIL(v, t, k_aura_applied);
        PyObject *c = PySet_New(v);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_aura_applied, c);
        Py_DECREF(c);
    }
    { /* duel: dict(...) if duel else None */
        GET_OR_FAIL(v, t, k_duel);
        PyObject *c;
        if (v == Py_None)
            c = Py_NewRef(Py_None);
        else if (PyDict_Check(v))
            c = PyDict_Copy(v);
        else
            c = Py_XNewRef(v);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(d, k_duel, c);
        Py_DECREF(c);
    }
    COPY_PLAIN(k_extra_turn_flag);
    COPY_PLAIN(k_turn_index);
    COPY_PLAIN(k_strange_energy);
    COPY_PLAIN(k_gamble_k);

done:
    Py_XDECREF(d);
    if (bad) {
        Py_DECREF(nt);
        return NULL;
    }
    return nt;
fail:
    Py_XDECREF(d);
    Py_XDECREF(nt);
    return NULL;
#undef COPY_PLAIN
}

/* clone(game, Card, Team, Shield, Effect) -> new Game */
static PyObject *
fc_clone(PyObject *self, PyObject *args)
{
    PyObject *game, *card_cls, *team_cls, *shield_cls, *effect_cls;
    if (!PyArg_ParseTuple(args, "OOOOO", &game, &card_cls, &team_cls, &shield_cls, &effect_cls))
        return NULL;
    Card_t = card_cls;
    Team_t = team_cls;
    Shield_t = shield_cls;
    Effect_t = effect_cls;

    PyObject *ng = NULL, *gsrc = NULL, *gdst = NULL, *card_map = NULL, *team_map = NULL;
    PyObject *teams = NULL, *new_teams = NULL, *v = NULL;
    int bad = 0;
#define GOF(dst, src, key)                                          \
    do {                                                            \
        (dst) = g((src), (key));                                    \
        if (!(dst))                                                 \
            goto fail;                                              \
    } while (0)

    ng = new_inst((PyObject *)Py_TYPE(game));
    if (!ng)
        return NULL;
    gdst = inst_dict(ng);
    gsrc = PyObject_GenericGetDict(game, NULL);
    if (!gdst || !gsrc)
        goto fail;
    { /* ng.__dict__.update(game.__dict__) */
        Py_ssize_t pos = 0;
        PyObject *k, *val;
        while (PyDict_Next(gsrc, &pos, &k, &val)) {
            if (PyDict_SetItem(gdst, k, val) < 0)
                goto fail;
        }
    }
    Py_CLEAR(gsrc);

    card_map = PyDict_New();
    team_map = PyDict_New();
    if (!card_map || !team_map)
        goto fail;

    GOF(teams, game, k_teams);
    if (!PyList_Check(teams)) {
        PyErr_SetString(PyExc_TypeError, "game.teams must be a list");
        goto fail;
    }
    {
        Py_ssize_t n = PyList_GET_SIZE(teams);
        new_teams = PyList_New(n);
        if (!new_teams)
            goto fail;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *t = PyList_GET_ITEM(teams, i);
            PyObject *nt = clone_team(t, card_map);
            if (!nt)
                goto fail;
            PyList_SET_ITEM(new_teams, i, nt);
            PyObject *tid = g(t, k_tid);
            if (!tid || PyDict_SetItem(team_map, tid, nt) < 0) {
                Py_XDECREF(tid);
                goto fail;
            }
            Py_DECREF(tid);
        }
    }
    bad |= sp(gdst, k_teams, new_teams);
    Py_CLEAR(new_teams);
    Py_CLEAR(teams);

    GOF(v, game, k_deck);
    {
        PyObject *c = clone_card_list(v, card_map);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(gdst, k_deck, c);
        Py_DECREF(c);
    }
    GOF(v, game, k_discard_pile);
    {
        PyObject *c = clone_card_list(v, card_map);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(gdst, k_discard_pile, c);
        Py_DECREF(c);
    }
    GOF(v, game, k_current_team);
    {
        PyObject *r;
        if (v == Py_None)
            r = Py_NewRef(Py_None);
        else {
            PyObject *tid = g(v, k_tid);
            if (!tid) {
                Py_DECREF(v);
                goto fail;
            }
            r = PyDict_GetItemWithError(team_map, tid);
            Py_DECREF(tid);
            if (!r) {
                Py_DECREF(v);
                if (PyErr_Occurred())
                    goto fail;
                r = Py_NewRef(Py_None);
            } else
                Py_INCREF(r);
        }
        Py_DECREF(v);
        v = NULL;
        bad |= sp(gdst, k_current_team, r);
        Py_DECREF(r);
    }
    GOF(v, game, k_extra_ready);
    {
        Py_ssize_t n = PyList_Check(v) ? PyList_GET_SIZE(v) : 0;
        PyObject *nl = PyList_New(n);
        if (!nl) {
            Py_DECREF(v);
            goto fail;
        }
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *t = PyList_GET_ITEM(v, i);
            PyObject *tid = g(t, k_tid);
            if (!tid) {
                Py_DECREF(v);
                Py_DECREF(nl);
                goto fail;
            }
            PyObject *nt = PyDict_GetItemWithError(team_map, tid);
            Py_DECREF(tid);
            if (!nt) {
                Py_DECREF(v);
                Py_DECREF(nl);
                goto fail;
            }
            Py_INCREF(nt);
            PyList_SET_ITEM(nl, i, nt);
        }
        Py_DECREF(v);
        v = NULL;
        bad |= sp(gdst, k_extra_ready, nl);
        Py_DECREF(nl);
    }
    GOF(v, game, k_winner);
    {
        PyObject *r;
        if (v == Py_None)
            r = Py_NewRef(Py_None);
        else {
            PyObject *tid = g(v, k_tid);
            if (!tid) {
                Py_DECREF(v);
                goto fail;
            }
            r = PyDict_GetItemWithError(team_map, tid);
            Py_DECREF(tid);
            if (!r) {
                Py_DECREF(v);
                if (PyErr_Occurred())
                    goto fail;
                r = Py_NewRef(Py_None);
            } else
                Py_INCREF(r);
        }
        Py_DECREF(v);
        v = NULL;
        bad |= sp(gdst, k_winner, r);
        Py_DECREF(r);
    }
    GOF(v, game, k_duel);
    {
        PyObject *c;
        if (v == Py_None)
            c = Py_NewRef(Py_None);
        else if (PyDict_Check(v))
            c = PyDict_Copy(v);
        else
            c = Py_XNewRef(v);
        Py_DECREF(v);
        v = NULL;
        if (!c)
            goto fail;
        bad |= sp(gdst, k_duel, c);
        Py_DECREF(c);
    }
    { /* controllers={}, turn_hooks={}, human_tids=set(), log=[] */
        PyObject *e1 = PyDict_New(), *e2 = PyDict_New(), *e3 = PySet_New(NULL), *e4 = PyList_New(0);
        if (!e1 || !e2 || !e3 || !e4) {
            Py_XDECREF(e1); Py_XDECREF(e2); Py_XDECREF(e3); Py_XDECREF(e4);
            goto fail;
        }
        bad |= sp(gdst, k_controllers, e1);
        bad |= sp(gdst, k_turn_hooks, e2);
        bad |= sp(gdst, k_human_tids, e3);
        bad |= sp(gdst, k_log, e4);
        Py_DECREF(e1); Py_DECREF(e2); Py_DECREF(e3); Py_DECREF(e4);
    }

    Py_XDECREF(gsrc);
    Py_XDECREF(gdst);
    Py_XDECREF(card_map);
    Py_XDECREF(team_map);
    Py_XDECREF(teams);
    Py_XDECREF(new_teams);
    Py_XDECREF(v);
    if (bad) {
        Py_DECREF(ng);
        return NULL;
    }
    return ng;

fail:
    Py_XDECREF(gsrc);
    Py_XDECREF(gdst);
    Py_XDECREF(card_map);
    Py_XDECREF(team_map);
    Py_XDECREF(teams);
    Py_XDECREF(new_teams);
    Py_XDECREF(v);
    Py_XDECREF(ng);
    return NULL;
}


/* =====================================================================
 * 第二部分：SKL 字节码虚拟机（对应 skl/vm.py 的 VM.run）的 C 解释循环
 * ===================================================================== */
static PyObject *k_kits_str; /* 前向：init 里赋值 */
static PyObject *VMError_cls = NULL;
static PyObject *math_log10_fn = NULL, *math_log_fn = NULL;

static void
set_vm_err(const char *msg)
{
    PyErr_SetString(VMError_cls ? VMError_cls : PyExc_RuntimeError, msg);
}

static void
mem_store(PyObject *mem, int idx, PyObject *val) /* steals val */
{
    if (!val)
        return;
    PyObject *old = PyList_GET_ITEM(mem, idx);
    Py_INCREF(val);
    PyList_SET_ITEM(mem, idx, val);
    Py_DECREF(old);
    Py_DECREF(val);
}

/* int(mem[idx]) -> long；失败返回 -1 */
static int
mem_as_long(PyObject *mem, int idx, long *out)
{
    PyObject *v = PyList_GET_ITEM(mem, idx);
    if (PyLong_Check(v)) {
        *out = PyLong_AsLong(v);
        return PyErr_Occurred() ? -1 : 0;
    }
    if (PyFloat_Check(v)) {
        *out = (long)PyFloat_AS_DOUBLE(v);
        return 0;
    }
    PyObject *l = PyNumber_Long(v);
    if (!l)
        return -1;
    *out = PyLong_AsLong(l);
    Py_DECREF(l);
    return PyErr_Occurred() ? -1 : 0;
}

static inline PyObject *
mem_get(PyObject *mem, int idx)
{
    return PyList_GET_ITEM(mem, idx);
}

/* host 调用失败时返回 -1，否则 0。
 * 注意：不能把 va_list 直接喂给 PyObject_CallMethod（可变参函数），
 * 先用 Py_VaBuildValue 组参数元组再 PyObject_CallObject。 */
static int
call_host(PyObject *host, PyObject **res, const char *name, const char *fmt, ...)
{
    if (fmt == NULL) {
        PyObject *r = PyObject_CallMethod(host, name, NULL);
        if (!r)
            return -1;
        if (res) *res = r; else Py_DECREF(r);
        return 0;
    }
    va_list ap;
    va_start(ap, fmt);
    PyObject *tup = Py_VaBuildValue(fmt, ap);
    va_end(ap);
    if (!tup)
        return -1;
    PyObject *meth = PyObject_GetAttrString(host, name);
    if (!meth) { Py_DECREF(tup); return -1; }
    PyObject *out = PyObject_CallObject(meth, tup);
    Py_DECREF(meth);
    Py_DECREF(tup);
    if (!out)
        return -1;
    if (res) *res = out; else Py_DECREF(out);
    return 0;
}

/* 用缓存好的 host 方法 + 预分配参数元组调用：省掉每条指令的 GetAttr 字符串查找与 Py_VaBuildValue 解析 */
static int
call_ints(PyObject *fn, Py_ssize_t n, const long *vals)
{
    PyObject *tup = PyTuple_New(n);
    if (!tup)
        return -1;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *v = PyLong_FromLong(vals[i]);
        if (!v) { Py_DECREF(tup); return -1; }
        PyTuple_SET_ITEM(tup, i, v);
    }
    PyObject *r = PyObject_CallObject(fn, tup);
    Py_DECREF(tup);
    if (!r)
        return -1;
    Py_DECREF(r);
    return 0;
}

static PyObject *
fc_set_vm_error(PyObject *self, PyObject *args)
{
    PyObject *cls;
    if (!PyArg_ParseTuple(args, "O", &cls))
        return NULL;
    Py_XDECREF(VMError_cls);
    VMError_cls = Py_NewRef(cls);
    Py_RETURN_NONE;
}

static PyObject *
vm_run_impl(PyObject *code, PyObject *mem, PyObject *host, PyObject *rng, int step_limit, int entry)
{
    if (!PyList_Check(code) || !PyList_Check(mem)) {
        PyErr_SetString(PyExc_TypeError, "code/mem must be lists");
        return NULL;
    }
    Py_ssize_t n_code = PyList_GET_SIZE(code);
    long pc = entry;
    long steps = 0;
    PyObject *res = NULL;
    /* 每跑一次 VM 只取一次 host 的绑定方法（原先每条指令都 PyObject_GetAttrString 一次） */
    PyObject *h_atk = NULL, *h_draw = NULL, *h_trm = NULL, *h_eff_crt = NULL,
             *h_eff_get = NULL, *h_eff_clr = NULL, *h_on_ret = NULL;
    h_atk = PyObject_GetAttrString(host, "atk");
    h_draw = PyObject_GetAttrString(host, "draw");
    h_trm = PyObject_GetAttrString(host, "trm");
    h_eff_crt = PyObject_GetAttrString(host, "eff_crt");
    h_eff_get = PyObject_GetAttrString(host, "eff_get");
    h_eff_clr = PyObject_GetAttrString(host, "eff_clr");
    h_on_ret = PyObject_GetAttrString(host, "on_ret");
#define VM_RETURN(x) do { Py_XDECREF(h_atk); Py_XDECREF(h_draw); Py_XDECREF(h_trm); Py_XDECREF(h_eff_crt); \
        Py_XDECREF(h_eff_get); Py_XDECREF(h_eff_clr); Py_XDECREF(h_on_ret); return (x); } while (0)
#define VM_FAIL() do { Py_XDECREF(h_atk); Py_XDECREF(h_draw); Py_XDECREF(h_trm); Py_XDECREF(h_eff_crt); \
        Py_XDECREF(h_eff_get); Py_XDECREF(h_eff_clr); Py_XDECREF(h_on_ret); return NULL; } while (0)
    if (!h_atk || !h_draw || !h_trm || !h_eff_crt || !h_eff_get || !h_eff_clr || !h_on_ret)
        VM_FAIL();

    for (;;) {
        steps++;
        if (steps > step_limit) {
            char buf[128];
            snprintf(buf, sizeof buf, "step limit exceeded (%d) at pc=%ld", step_limit, pc);
            set_vm_err(buf);
            return NULL;
        }
        if (pc < 0 || pc >= n_code) {
            if (call_ints(h_on_ret, 0, NULL) < 0)
                VM_FAIL();
            VM_RETURN(Py_NewRef(Py_None));
        }
        PyObject *wo = PyList_GET_ITEM(code, pc);
        unsigned int word = (unsigned int)PyLong_AsUnsignedLongMask(wo);
        unsigned int opcode = word >> 27;
        long cur = pc; /* 当前指令位置 */
        pc++;
        PyObject *a = NULL, *b = NULL, *r = NULL;
        switch (opcode) {
        case 0x00: { /* ATK */
            int targets = (word >> 23) & 0xF;
            int pierce = (word >> 21) & 1;
            long m, n, k;
            if ((word >> 22) & 1) {
                int addr = word & 0xFF;
                if (mem_as_long(mem, addr, &m) < 0 || mem_as_long(mem, (addr + 1) & 0xFF, &n) < 0 ||
                    mem_as_long(mem, (addr + 2) & 0xFF, &k) < 0)
                    return NULL;
            } else {
                m = word & 0x7F;
                n = (word >> 7) & 0x7F;
                k = (word >> 14) & 0x7F;
            }
            {
                long av[5] = {targets, m, n, k, pierce};
                if (call_ints(h_atk, 5, av) < 0)
                    VM_FAIL();
            }
            break;
        }
        case 0x01: { /* DRAW */
            int targets = (word >> 23) & 0xF;
            long count;
            if ((word >> 22) & 1) {
                if (mem_as_long(mem, word & 0xFF, &count) < 0)
                    return NULL;
            } else
                count = word & 0x7F;
            {
                long av[2] = {targets, count};
                if (call_ints(h_draw, 2, av) < 0)
                    VM_FAIL();
            }
            break;
        }
        case 0x02: { /* TRM */
            int scope = (word >> 25) & 0x3;
            int selector = (word >> 21) & 0xF;
            int kind = (word >> 19) & 0x3;
            unsigned int payload = word & 0x7FFFF;
            PyObject *val;
            if (kind == 0) {
                long sv = (payload & 0x40000) ? (long)payload - (1L << 19) : (long)payload;
                val = PyLong_FromLong(sv);
            } else if (kind == 1) {
                val = Py_NewRef(mem_get(mem, payload));
            } else if (kind == 2) {
                double d = PyFloat_AsDouble(mem_get(mem, payload));
                if (d == -1.0 && PyErr_Occurred())
                    return NULL;
                val = PyFloat_FromDouble(d);
            } else
                val = Py_NewRef(Py_None);
            if (!val)
                return NULL;
            r = PyObject_CallMethod(host, "trm", "iiiO", scope, selector, kind, val);
            Py_DECREF(val);
            if (!r)
                return NULL;
            Py_DECREF(r);
            break;
        }
        case 0x03: { /* EFF_CRT */
            int targets = (word >> 23) & 0xF;
            int eid = (word >> 15) & 0x7F;
            int duration = word & 0x7F;
            long data = (word >> 7) & 0xFF;
            if ((word >> 22) & 1) {
                if (mem_as_long(mem, data, &data) < 0)
                    return NULL;
            }
            {
                long av[4] = {targets, eid, data, duration};
                if (call_ints(h_eff_crt, 4, av) < 0)
                    VM_FAIL();
            }
            break;
        }
        case 0x04: { /* EFF_GET */
            int eid = (word >> 20) & 0x7F;
            int slot = (word >> 12) & 0xFF;
            {
                long av[1] = {eid};
                PyObject *tup = PyTuple_New(1);
                if (!tup) VM_FAIL();
                PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(eid));
                r = PyObject_CallObject(h_eff_get, tup);
                Py_DECREF(tup);
            }
            if (!r)
                VM_FAIL();
            PyObject *iv = PyNumber_Long(r);
            Py_DECREF(r);
            if (!iv)
                return NULL;
            mem_store(mem, slot, iv);
            break;
        }
        case 0x05: { /* EFF_CLR */
            int mode = (word >> 25) & 0x3;
            int targets = (word >> 21) & 0xF;
            int eid = (word >> 14) & 0x7F;
            {
                long av[3] = {mode, targets, eid};
                if (call_ints(h_eff_clr, 3, av) < 0)
                    VM_FAIL();
            }
            break;
        }
        case 0x06: { /* JZ */
            int is_ptr = (word >> 26) & 1;
            int cond = (word >> 18) & 0xFF;
            unsigned int pay = word & 0x3FFFF;
            long offset = (pay & 0x20000) ? (long)pay - (1L << 18) : (long)pay;
            PyObject *val;
            if (is_ptr) {
                val = mem_get(mem, cond);
                Py_INCREF(val);
            } else {
                val = PyLong_FromLong(cond);
            }
            int t = PyObject_IsTrue(val);
            Py_DECREF(val);
            if (t < 0)
                return NULL;
            if (t == 0)
                pc = cur + offset;
            break;
        }
        case 0x07: { /* JMP */
            unsigned int pay = word & 0x3FFFFF;
            long offset = (pay & 0x200000) ? (long)pay - (1L << 22) : (long)pay;
            pc = cur + offset;
            break;
        }
        case 0x08: case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x0E:
        case 0x0F: case 0x10: case 0x11: case 0x12: case 0x13: case 0x14: { /* ALU */
            int ia = (word >> 19) & 0xFF, ib = (word >> 11) & 0xFF, dst = (word >> 3) & 0xFF;
            a = mem_get(mem, ia);
            b = mem_get(mem, ib);
            Py_INCREF(a);
            Py_INCREF(b);
            r = NULL;
            if (opcode >= 0x0F) {
                int cmp;
                switch (opcode) {
                case 0x0F: cmp = Py_GT; break;
                case 0x10: cmp = Py_GE; break;
                case 0x11: cmp = Py_LT; break;
                case 0x12: cmp = Py_LE; break;
                case 0x13: cmp = Py_EQ; break;
                default:   cmp = Py_NE; break;
                }
                int c = PyObject_RichCompareBool(a, b, cmp);
                if (c < 0)
                    r = NULL;
                else
                    r = PyLong_FromLong(c);
            } else if (opcode == 0x08) r = PyNumber_Add(a, b);
            else if (opcode == 0x09) r = PyNumber_Subtract(a, b);
            else if (opcode == 0x0A) r = PyNumber_Multiply(a, b);
            else if (opcode == 0x0B) {
                r = PyNumber_TrueDivide(a, b);
                if (!r && PyErr_ExceptionMatches(PyExc_ZeroDivisionError)) {
                    PyErr_Clear();
                    char buf[96];
                    snprintf(buf, sizeof buf, "division by zero at pc=%ld", cur);
                    set_vm_err(buf);
                }
            } else if (opcode == 0x0C) {
                r = PyNumber_Power(a, b, Py_None);
                if (!r && PyErr_ExceptionMatches(PyExc_OverflowError)) {
                    PyErr_Clear();
                    char buf[96];
                    snprintf(buf, sizeof buf, "numeric overflow at pc=%ld", cur);
                    set_vm_err(buf);
                }
            } else { /* LOG10 / LN：直接调用 CPython 的 math.log10 / math.log，保证与纯 Python 版逐位一致 */
                double da = PyFloat_AsDouble(a);
                if (da == -1.0 && PyErr_Occurred()) {
                    r = NULL;
                } else if (da <= 0) {
                    char buf[96];
                    snprintf(buf, sizeof buf, "%s of non-positive at pc=%ld", opcode == 0x0D ? "log10" : "ln", cur);
                    set_vm_err(buf);
                    r = NULL;
                } else if (opcode == 0x0D && math_log10_fn) {
                    r = PyObject_CallOneArg(math_log10_fn, a);
                } else if (math_log_fn) {
                    r = PyObject_CallOneArg(math_log_fn, a);
                } else {
                    r = PyFloat_FromDouble(opcode == 0x0D ? log10(da) : log(da));
                }
            }
            Py_DECREF(a);
            Py_DECREF(b);
            if (!r)
                return NULL;
            mem_store(mem, dst, r);
            break;
        }
        case 0x15: { /* MOVI */
            unsigned int pay = (word >> 11) & 0xFFFF;
            long imm = (pay & 0x8000) ? (long)pay - (1L << 16) : (long)pay;
            PyObject *v = PyLong_FromLong(imm);
            if (!v)
                return NULL;
            mem_store(mem, word & 0xFF, v);
            break;
        }
        case 0x16: { /* MOVR */
            int src = (word >> 19) & 0xFF, dst = (word >> 11) & 0xFF;
            PyObject *v = mem_get(mem, src);
            Py_INCREF(v);
            PyObject *old = mem_get(mem, dst);
            PyList_SET_ITEM(mem, dst, v);
            Py_DECREF(old);
            break;
        }
        case 0x17: { /* RAND */
            int dst = word & 0xFF;
            r = PyObject_CallMethod(rng, "randrange", "i", 1000);
            if (!r)
                return NULL;
            mem_store(mem, dst, r);
            break;
        }
        case 0x18: { /* RET */
            if (call_ints(h_on_ret, 0, NULL) < 0)
                VM_FAIL();
            VM_RETURN(Py_NewRef(Py_None));
        }
        case 0x19: { /* ADDI */
            int ia = (word >> 19) & 0xFF;
            unsigned int pay = (word >> 11) & 0xFF;
            long imm = (pay & 0x80) ? (long)pay - (1L << 8) : (long)pay;
            int dst = word & 0xFF;
            a = mem_get(mem, ia);
            if (PyLong_Check(a)) {
                long x = PyLong_AsLong(a);
                if (x == -1 && PyErr_Occurred()) {
                    PyErr_Clear();
                    goto addi_generic;
                }
                r = PyLong_FromLong(x + imm);
            } else {
addi_generic:;
                PyObject *im = PyLong_FromLong(imm);
                if (!im)
                    return NULL;
                r = PyNumber_Add(a, im);
                Py_DECREF(im);
            }
            if (!r)
                return NULL;
            mem_store(mem, dst, r);
            break;
        }
        case 0x1A: /* NOP */
            break;
        case 0x1B: { /* FLOOR */
            int src = (word >> 19) & 0xFF, dst = (word >> 11) & 0xFF;
            a = mem_get(mem, src);
            if (PyLong_Check(a)) {
                r = Py_NewRef(a);
            } else {
                r = PyNumber_Long(a);
            }
            if (!r)
                return NULL;
            mem_store(mem, dst, r);
            break;
        }
        default: {
            char buf[64];
            snprintf(buf, sizeof buf, "illegal opcode 0x%02X at pc=%ld", opcode, cur);
            set_vm_err(buf);
            return NULL;
        }
        }
    }
    return res;
}

static PyObject *
fc_vm_run(PyObject *self, PyObject *args)
{
    PyObject *code, *mem, *host, *rng;
    int step_limit, entry;
    if (!PyArg_ParseTuple(args, "OOOiiO", &code, &mem, &host, &step_limit, &entry, &rng))
        return NULL;
    return vm_run_impl(code, mem, host, rng, step_limit, entry);
}

/* =====================================================================
 * 第三部分：Team 的效果查询小函数（被调用几百万次的热点）
 * ===================================================================== */
static PyObject *
eff_list_of(PyObject *team)
{
    return g(team, k_effects);
}

static PyObject *
fc_team_has_effect(PyObject *self, PyObject *args)
{
    PyObject *team, *key;
    if (!PyArg_ParseTuple(args, "OO", &team, &key))
        return NULL;
    PyObject *effs = eff_list_of(team);
    if (!effs)
        return NULL;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) {
            Py_DECREF(effs);
            return NULL;
        }
        int eq = (k == key) ? 1 : PyObject_RichCompareBool(k, key, Py_EQ);
        Py_DECREF(k);
        if (eq < 0) {
            Py_DECREF(effs);
            return NULL;
        }
        if (eq) {
            Py_DECREF(effs);
            Py_RETURN_TRUE;
        }
    }
    Py_DECREF(effs);
    Py_RETURN_FALSE;
}

static PyObject *
fc_team_effect_count(PyObject *self, PyObject *args)
{
    PyObject *team, *key;
    if (!PyArg_ParseTuple(args, "OO", &team, &key))
        return NULL;
    PyObject *effs = eff_list_of(team);
    if (!effs)
        return NULL;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    long cnt = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) {
            Py_DECREF(effs);
            return NULL;
        }
        int eq = (k == key) ? 1 : PyObject_RichCompareBool(k, key, Py_EQ);
        Py_DECREF(k);
        if (eq < 0) {
            Py_DECREF(effs);
            return NULL;
        }
        if (eq)
            cnt++;
    }
    Py_DECREF(effs);
    return PyLong_FromLong(cnt);
}

/* effect_sum(*keys) */
static PyObject *
fc_team_effect_sum(PyObject *self, PyObject *args)
{
    /* args = (team, k1, k2, ...) */
    Py_ssize_t nk = PyTuple_GET_SIZE(args);
    if (nk < 1) {
        PyErr_SetString(PyExc_TypeError, "need team");
        return NULL;
    }
    PyObject *team = PyTuple_GET_ITEM(args, 0);
    PyObject *effs = eff_list_of(team);
    if (!effs)
        return NULL;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    int all_long = 1;
    long total = 0;
    PyObject *acc = NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) {
            Py_XDECREF(acc);
            Py_DECREF(effs);
            return NULL;
        }
        int hit = 0;
        for (Py_ssize_t j = 1; j < nk; j++) {
            PyObject *kj = PyTuple_GET_ITEM(args, j);
            if (k == kj || PyObject_RichCompareBool(k, kj, Py_EQ) == 1) {
                hit = 1;
                break;
            }
            if (PyErr_Occurred()) {
                Py_DECREF(k);
                Py_XDECREF(acc);
                Py_DECREF(effs);
                return NULL;
            }
        }
        Py_DECREF(k);
        if (!hit)
            continue;
        PyObject *d = g(e, k_data);
        if (!d) {
            Py_XDECREF(acc);
            Py_DECREF(effs);
            return NULL;
        }
        if (all_long && PyLong_Check(d)) {
            total += PyLong_AsLong(d);
            if (PyErr_Occurred())
                PyErr_Clear();
        } else {
            if (all_long) {
                acc = PyLong_FromLong(total);
                all_long = 0;
            }
            PyObject *na = PyNumber_Add(acc, d);
            Py_DECREF(acc);
            Py_DECREF(d);
            if (!na) {
                Py_DECREF(effs);
                return NULL;
            }
            acc = na;
            continue;
        }
        Py_DECREF(d);
    }
    Py_DECREF(effs);
    if (all_long)
        return PyLong_FromLong(total);
    return acc;
}

/* effects_of(key=None, eid=None) -> list[Effect] */
static PyObject *
fc_team_effects_of(PyObject *self, PyObject *args)
{
    PyObject *team, *key = Py_None, *eid = Py_None;
    if (!PyArg_ParseTuple(args, "O|OO", &team, &key, &eid))
        return NULL;
    PyObject *effs = eff_list_of(team);
    if (!effs)
        return NULL;
    PyObject *out = PyList_New(0);
    if (!out) {
        Py_DECREF(effs);
        return NULL;
    }
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        int ok = 1;
        if (key != Py_None) {
            PyObject *k = g(e, k_key);
            if (!k) {
                Py_DECREF(out); Py_DECREF(effs); return NULL;
            }
            ok = (k == key) || PyObject_RichCompareBool(k, key, Py_EQ) == 1;
            Py_DECREF(k);
            if (ok <= 0 && PyErr_Occurred()) {
                Py_DECREF(out); Py_DECREF(effs); return NULL;
            }
        }
        if (ok && eid != Py_None) {
            PyObject *v = g(e, k_eid);
            if (!v) {
                Py_DECREF(out); Py_DECREF(effs); return NULL;
            }
            ok = (v == eid) || PyObject_RichCompareBool(v, eid, Py_EQ) == 1;
            Py_DECREF(v);
        }
        if (ok) {
            if (PyList_Append(out, e) < 0) {
                Py_DECREF(out); Py_DECREF(effs); return NULL;
            }
        }
    }
    Py_DECREF(effs);
    return out;
}


/* ---- 以 METH_METHOD|METH_FASTCALL 暴露，可直接当 Team 的方法（self 自动绑定） ---- */
static PyObject *
th_has_effect(PyObject *team, PyObject *key)
{
    PyObject *effs = eff_list_of(team);
    if (!effs)
        return NULL;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) { Py_DECREF(effs); return NULL; }
        int eq = (k == key) ? 1 : PyObject_RichCompareBool(k, key, Py_EQ);
        Py_DECREF(k);
        if (eq < 0) { Py_DECREF(effs); return NULL; }
        if (eq) { Py_DECREF(effs); Py_RETURN_TRUE; }
    }
    Py_DECREF(effs);
    Py_RETURN_FALSE;
}

static PyObject *
th_effect_count(PyObject *team, PyObject *key)
{
    PyObject *effs = eff_list_of(team);
    if (!effs)
        return NULL;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    long cnt = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) { Py_DECREF(effs); return NULL; }
        int eq = (k == key) ? 1 : PyObject_RichCompareBool(k, key, Py_EQ);
        Py_DECREF(k);
        if (eq < 0) { Py_DECREF(effs); return NULL; }
        if (eq) cnt++;
    }
    Py_DECREF(effs);
    return PyLong_FromLong(cnt);
}

/* keys 数组里的字符串若不在某个 effect 的 key 上 → 不匹配 */
static PyObject *
th_effect_sum(PyObject *team, PyObject *const *keys, Py_ssize_t nk)
{
    PyObject *effs = eff_list_of(team);
    if (!effs)
        return NULL;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    int all_long = 1;
    long total = 0;
    PyObject *acc = NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) { Py_XDECREF(acc); Py_DECREF(effs); return NULL; }
        int hit = 0;
        for (Py_ssize_t j = 0; j < nk; j++) {
            if (k == keys[j]) { hit = 1; break; }
            int rc = PyObject_RichCompareBool(k, keys[j], Py_EQ);
            if (rc < 0) { Py_DECREF(k); Py_XDECREF(acc); Py_DECREF(effs); return NULL; }
            if (rc) { hit = 1; break; }
        }
        Py_DECREF(k);
        if (!hit)
            continue;
        PyObject *d = g(e, k_data);
        if (!d) { Py_XDECREF(acc); Py_DECREF(effs); return NULL; }
        if (all_long && PyLong_Check(d)) {
            total += PyLong_AsLong(d);
            if (PyErr_Occurred()) { PyErr_Clear(); all_long = 0; }
        } else {
            if (all_long) { acc = PyLong_FromLong(total); all_long = 0; }
            PyObject *na = PyNumber_Add(acc, d);
            Py_DECREF(acc);
            if (!na) { Py_DECREF(d); Py_DECREF(effs); return NULL; }
            acc = na;
        }
        Py_DECREF(d);
    }
    Py_DECREF(effs);
    if (all_long)
        return PyLong_FromLong(total);
    return acc;
}

static PyObject *
th_effects_of(PyObject *team, PyObject *key, PyObject *eid)
{
    PyObject *effs = eff_list_of(team);
    if (!effs)
        return NULL;
    PyObject *out = PyList_New(0);
    if (!out) { Py_DECREF(effs); return NULL; }
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        int ok = 1;
        if (key != Py_None) {
            PyObject *k = g(e, k_key);
            if (!k) { Py_DECREF(out); Py_DECREF(effs); return NULL; }
            if (k != key) {
                int rc = PyObject_RichCompareBool(k, key, Py_EQ);
                Py_DECREF(k);
                if (rc < 0) { Py_DECREF(out); Py_DECREF(effs); return NULL; }
                ok = rc;
            } else
                Py_DECREF(k);
        }
        if (ok && eid != Py_None) {
            PyObject *v = g(e, k_eid);
            if (!v) { Py_DECREF(out); Py_DECREF(effs); return NULL; }
            int rc = (v == eid) ? 1 : PyObject_RichCompareBool(v, eid, Py_EQ);
            Py_DECREF(v);
            if (rc < 0) { Py_DECREF(out); Py_DECREF(effs); return NULL; }
            ok = rc;
        }
        if (ok && PyList_Append(out, e) < 0) { Py_DECREF(out); Py_DECREF(effs); return NULL; }
    }
    Py_DECREF(effs);
    return out;
}

static PyObject *
fa_has_effect(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    if (nargs < 1) { PyErr_SetString(PyExc_TypeError, "has_effect(key)"); return NULL; }
    return th_has_effect(team, args[0]);
}

static PyObject *
fa_effect_count(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    if (nargs < 1) { PyErr_SetString(PyExc_TypeError, "effect_count(key)"); return NULL; }
    return th_effect_count(team, args[0]);
}

static PyObject *
fa_effect_sum(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    return th_effect_sum(team, args, nargs);
}

static PyObject *
fa_effects_of(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *key = nargs > 0 ? args[0] : Py_None;
    PyObject *eid = nargs > 1 ? args[1] : Py_None;
    return th_effects_of(team, key, eid);
}

static PyObject *ft_hand_speed(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
static PyObject *ft_speed(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
static PyObject *ft_action_value(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
static PyObject *ft_shield_total(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/* 一个不实例化的“类型”，只为生成 method_descriptor（可直接挂到 Team 上当方法） */
static PyMethodDef team_methoddefs[] = {
    {"has_effect", (PyCFunction)fa_has_effect, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"effect_count", (PyCFunction)fa_effect_count, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"effect_sum", (PyCFunction)fa_effect_sum, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"effects_of", (PyCFunction)fa_effects_of, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"ft_hand_speed", (PyCFunction)(void(*)(void))ft_hand_speed, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"ft_speed", (PyCFunction)(void(*)(void))ft_speed, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"ft_action_value", (PyCFunction)(void(*)(void))ft_action_value, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"ft_shield_total", (PyCFunction)(void(*)(void))ft_shield_total, METH_FASTCALL | METH_KEYWORDS, NULL},
    {NULL, NULL, 0, NULL}};

static PyTypeObject FastMixin = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_fastclone.FastMixin",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_methods = team_methoddefs,
};


/* =====================================================================
 * 第四部分：ai/env.py 的 evaluate()（strong / greedy / master 搜索里被调最多的评分函数）
 * ===================================================================== */
static int
key_is(PyObject *k, const char *s)
{
    return PyUnicode_Check(k) && PyUnicode_CompareWithASCIIString(k, s) == 0;
}

static PyObject *s_assets_k, *s_kits_k;
static PyObject *
kit_of(PyObject *game, PyObject *card)
{
    /* game.assets.kit(card.key) -> dict（失败返回 NULL） */
    PyObject *assets = g(game, s_assets_k);
    if (!assets) return NULL;
    PyObject *kits = g(assets, s_kits_k);
    Py_DECREF(assets);
    if (!kits) return NULL;
    PyObject *ck = g(card, k_key);
    if (!ck) { Py_DECREF(kits); return NULL; }
    PyObject *kit = PyDict_GetItemWithError(kits, ck);
    Py_DECREF(ck);
    Py_DECREF(kits);
    if (!kit) {
        if (PyErr_Occurred()) return NULL;
        return Py_NewRef(Py_None);
    }
    return Py_NewRef(kit);
}

static int
team_shields_total(PyObject *t, long *out)
{
    PyObject *sh = g(t, k_shields);
    if (!sh) return -1;
    long tot = 0;
    if (PyList_Check(sh)) {
        Py_ssize_t n = PyList_GET_SIZE(sh);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *a = g(PyList_GET_ITEM(sh, i), k_amount);
            if (!a) { Py_DECREF(sh); return -1; }
            tot += PyLong_AsLong(a);
            Py_DECREF(a);
        }
    }
    Py_DECREF(sh);
    *out = tot;
    return 0;
}

static int
team_eff_sum(PyObject *t, PyObject *keystr, long *out)
{
    PyObject *effs = g(t, k_effects);
    if (!effs) return -1;
    long sum = 0;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) { Py_DECREF(effs); return -1; }
        int eq = (k == keystr) ? 1 : (PyUnicode_Check(k) && PyUnicode_Check(keystr) &&
                                      PyUnicode_Compare(k, keystr) == 0);
        Py_DECREF(k);
        if (eq) {
            PyObject *d = g(e, k_data);
            if (!d) { Py_DECREF(effs); return -1; }
            sum += PyLong_AsLong(d);
            Py_DECREF(d);
        }
    }
    Py_DECREF(effs);
    *out = sum;
    return 0;
}

static int
team_has_eff_key(PyObject *t, PyObject *keystr, int *out)
{
    PyObject *effs = g(t, k_effects);
    if (!effs) return -1;
    int hit = 0;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) { Py_DECREF(effs); return -1; }
        if (PyUnicode_Check(k) && PyUnicode_Check(keystr) && PyUnicode_Compare(k, keystr) == 0)
            hit = 1;
        Py_DECREF(k);
        if (hit) break;
    }
    Py_DECREF(effs);
    *out = hit;
    return 0;
}

/* 等价于 Game.ult_ready(team, card) */
static int
ult_ready_impl(PyObject *game, PyObject *team, PyObject *card, int *out)
{
    PyObject *kit = kit_of(game, card);
    if (!kit) return -1;
    PyObject *skills = PyDict_GetItemString(kit, "skills");
    PyObject *sd = NULL;
    if (skills && PyDict_Check(skills))
        sd = PyDict_GetItemString(skills, "ult");
    if (!sd || !PyDict_Check(sd)) { Py_DECREF(kit); *out = 0; return 0; }
    int r = 0;
    /* LOCK5 + 5★ */
    PyObject *st = g(card, k_stars);
    if (!st) { Py_DECREF(kit); return -1; }
    long stars = PyLong_AsLong(st);
    Py_DECREF(st);
    if (stars >= 5) {
        PyObject *lk = PyUnicode_FromString("LOCK5");
        int he = 0;
        if (!lk || team_has_eff_key(team, lk, &he) < 0) { Py_XDECREF(lk); Py_DECREF(kit); return -1; }
        Py_DECREF(lk);
        if (he) { Py_DECREF(kit); *out = 0; return 0; }
    }
    PyObject *blk = PyDict_GetItemString(sd, "blocked_by_effect");
    if (blk && blk != Py_None && PyObject_IsTrue(blk)) {
        int he = 0;
        if (team_has_eff_key(team, blk, &he) < 0) { Py_DECREF(kit); return -1; }
        if (he) { Py_DECREF(kit); *out = 0; return 0; }
    }
    PyObject *first = PyDict_GetItemString(sd, "ult_cond_first");
    PyObject *cond = NULL;
    if (first && first != Py_None && PyObject_IsTrue(first)) {
        PyObject *mem = g(card, k_mem);
        if (!mem) { Py_DECREF(kit); return -1; }
        PyObject *m127 = PyList_GetItem(mem, 0x7F);
        long v = m127 ? PyLong_AsLong(m127) : 0;
        int use_first = (v == 0);
        Py_DECREF(mem);
        if (use_first) cond = first;
    }
    if (!cond) {
        PyObject *c2 = PyDict_GetItemString(sd, "ult_cond");
        if (c2 && c2 != Py_None && PyObject_IsTrue(c2)) cond = c2;
    }
    if (cond) {
        PyObject *eff = PyDict_GetItemString(cond, "effect");
        PyObject *mn = PyDict_GetItemString(cond, "min");
        if (!eff) { Py_DECREF(kit); return -1; }
        long s = 0;
        if (team_eff_sum(team, eff, &s) < 0) { Py_DECREF(kit); return -1; }
        long m = mn ? PyLong_AsLong(mn) : 0;
        r = (s >= m);
    } else {
        PyObject *ec = PyDict_GetItemString(sd, "energy_cost");
        long cost = ec ? PyLong_AsLong(ec) : 100;
        PyObject *en = g(card, k_energy);
        if (!en) { Py_DECREF(kit); return -1; }
        double e = PyFloat_AsDouble(en);
        Py_DECREF(en);
        r = (e >= (double)cost - 1e-9);
    }
    Py_DECREF(kit);
    *out = r;
    return 0;
}

static int
energy_cap_impl(PyObject *game, PyObject *card, long *out)
{
    PyObject *kit = kit_of(game, card);
    if (!kit) return -1;
    PyObject *v = PyDict_GetItemString(kit, "energy_cap");
    long cap = 100;
    if (v) {
        if (PyLong_Check(v)) cap = PyLong_AsLong(v);
        else if (PyFloat_Check(v)) cap = (long)PyFloat_AS_DOUBLE(v);
    }
    Py_DECREF(kit);
    *out = cap;
    return 0;
}

/* CPython 3.12 起 sum() 对 float 用 Neumaier 补偿求和，这里照抄以做到逐位一致 */
static double
neumaier_sum(const double *v, Py_ssize_t n)
{
    double s = 0.0, c = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double x = v[i], t = s + x;
        if (fabs(s) >= fabs(x))
            c += (s - t) + x;
        else
            c += (x - t) + s;
        s = t;
    }
    return s + c;
}

static int
cmp_desc(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? 1 : (x > y ? -1 : 0);
}

/* evaluate(game, me_tid) -> float：与 ai/env.py 的 evaluate 逐步同序，保证浮点结果逐位一致 */
static PyObject *
fc_evaluate(PyObject *self, PyObject *args)
{
    PyObject *game, *tid_obj;
    if (!PyArg_ParseTuple(args, "OO", &game, &tid_obj))
        return NULL;
    long tid = PyLong_AsLong(tid_obj);
    PyObject *teams = g(game, k_teams);
    if (!teams) return NULL;
    Py_ssize_t nt = PyList_GET_SIZE(teams);
    PyObject *me = NULL;
    for (Py_ssize_t i = 0; i < nt; i++) {
        PyObject *t = PyList_GET_ITEM(teams, i);
        PyObject *tidv = g(t, k_tid);
        if (!tidv) { Py_DECREF(teams); return NULL; }
        long tv = PyLong_AsLong(tidv);
        Py_DECREF(tidv);
        if (tv == tid) { me = t; break; }
    }
    if (!me) { Py_DECREF(teams); return PyFloat_FromDouble(-1e9); }
    PyObject *alive_v = g(me, k_alive);
    int me_alive = alive_v ? PyObject_IsTrue(alive_v) : 0;
    Py_XDECREF(alive_v);
    if (!me_alive) { Py_DECREF(teams); return PyFloat_FromDouble(-1e6); }
    /* alive_others */
    int n_alive_other = 0;
    for (Py_ssize_t i = 0; i < nt; i++) {
        PyObject *t = PyList_GET_ITEM(teams, i);
        if (t == me) continue;
        PyObject *a = g(t, k_alive);
        int al = a ? PyObject_IsTrue(a) : 0;
        Py_XDECREF(a);
        if (al) n_alive_other++;
    }
    if (n_alive_other == 0) { Py_DECREF(teams); return PyFloat_FromDouble(1e6); }

    double score = 0.0;
    long bad = 0;
    PyObject *hand = g(me, k_hand);
    if (!hand) { bad = 1; goto done; }
    Py_ssize_t nh = PyList_GET_SIZE(hand);
    /* ---- _hand_quality ---- */
    {
        Py_ssize_t cap = nh > 64 ? nh : 64;
        double stack_vals[256];
        double *vals = (nh <= 256) ? stack_vals : (double *)PyMem_Malloc(sizeof(double) * nh);
        for (Py_ssize_t i = 0; i < nh; i++) {
            PyObject *c = PyList_GET_ITEM(hand, i);
            PyObject *kit = kit_of(game, c);
            if (!kit) { if (vals != stack_vals) PyMem_Free(vals); Py_DECREF(hand); bad = 1; goto done; }
            double v = 0.9;
            PyObject *sk = PyDict_GetItemString(kit, "skills");
            if (sk && sk != Py_None && PyObject_IsTrue(sk)) v += 0.5;
            Py_DECREF(kit);
            PyObject *st = g(c, k_stars);
            if (!st) { if (vals != stack_vals) PyMem_Free(vals); Py_DECREF(hand); bad = 1; goto done; }
            long stars = PyLong_AsLong(st);
            Py_DECREF(st);
            if (stars >= 5) v += 0.3;
            vals[i] = v;
        }
        qsort(vals, nh, sizeof(double), cmp_desc);
        double s1 = 0.0, s2 = 0.0;
        if (nh <= 20) {
            s1 = neumaier_sum(vals, nh);
        } else {
            s1 = neumaier_sum(vals, 20);
            s2 = neumaier_sum(vals + 20, nh - 20);
        }
        score += s1 + s2 * 0.1;
        if (vals != stack_vals) PyMem_Free(vals);
        (void)cap;
    }
    /* ---- shields / sp ---- */
    {
        long sh = 0;
        if (team_shields_total(me, &sh) < 0) { Py_DECREF(hand); bad = 1; goto done; }
        score += (double)sh * 0.5;
    }
    {
        PyObject *sp = g(me, k_sp);
        if (!sp) { Py_DECREF(hand); bad = 1; goto done; }
        long v = PyLong_AsLong(sp);
        Py_DECREF(sp);
        score += (double)v * 0.6;
    }
    /* ---- 手牌能量 & 终结技就绪 ---- */
    for (Py_ssize_t i = 0; i < nh; i++) {
        PyObject *c = PyList_GET_ITEM(hand, i);
        long cap = 0;
        if (energy_cap_impl(game, c, &cap) < 0) { Py_DECREF(hand); bad = 1; goto done; }
        if (cap > 0) {
            PyObject *en = g(c, k_energy);
            if (!en) { Py_DECREF(hand); bad = 1; goto done; }
            double e = PyFloat_AsDouble(en);
            Py_DECREF(en);
            double r = e / (double)cap;
            if (r < 0.0) r = 0.0;
            if (r > 1.0) r = 1.0;
            score += r * 1.6;
        }
        int ur = 0;
        if (ult_ready_impl(game, me, c, &ur) < 0) { Py_DECREF(hand); bad = 1; goto done; }
        if (ur) score += 3.0;
    }
    /* ---- 奇能 ---- */
    {
        PyObject *gk = g(me, k_gamble_k);
        PyObject *se = g(me, k_strange_energy);
        if (!gk || !se) { Py_XDECREF(gk); Py_XDECREF(se); Py_DECREF(hand); bad = 1; goto done; }
        double k = PyFloat_AsDouble(gk);
        long s = PyLong_AsLong(se);
        Py_DECREF(gk); Py_DECREF(se);
        /* Python 里是 score += A + B（先算 A+B 再加），这里必须同样只加一次 */
        score += ((k < 200.0) ? k : 200.0) * 0.05 + ((double)(s < 50 ? s : 50)) * 0.04;
    }
    /* ---- 我的效果 ---- */
    {
        PyObject *effs = g(me, k_effects);
        if (!effs) { Py_DECREF(hand); bad = 1; goto done; }
        Py_ssize_t n = PyList_GET_SIZE(effs);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *e = PyList_GET_ITEM(effs, i);
            PyObject *k = g(e, k_key);
            PyObject *d = g(e, k_data);
            if (!k || !d) { Py_XDECREF(k); Py_XDECREF(d); Py_DECREF(effs); Py_DECREF(hand); bad = 1; goto done; }
            double dv = PyLong_AsLong(d); /* e.data 为整数 */
            Py_DECREF(d);
            if (key_is(k, "DMG_UP") || key_is(k, "RM_UP") || key_is(k, "HUOHUO_UP") || key_is(k, "LUOCHA_UP") ||
                key_is(k, "HERTA_UP") || key_is(k, "BASIC_UP"))
                score += (dv < 300.0 ? dv : 300.0) * 0.035;
            else if (key_is(k, "BURN_FULL") || key_is(k, "AHHA_TIME")) score += 6.0;
            else if (key_is(k, "FORM")) score += 8.0 + 2.0 * dv;
            else if (key_is(k, "EXTRA_TURN_UP")) score += 5.0;
            else if (key_is(k, "DUEL")) score += 4.0;
            else if (key_is(k, "SHIELD") || key_is(k, "SUNDAY_READY")) score += 3.0;
            else if (key_is(k, "HAND_CUT")) score -= 3.0 * dv;
            else if (key_is(k, "TAUNT")) score -= 0.5;
            else if (key_is(k, "SPARK")) score += (dv < 30.0 ? dv : 30.0) * 0.30;
            else if (key_is(k, "WISDOM")) score += (dv < 5.0 ? dv : 5.0) * 2.0;
            else if (key_is(k, "LAW")) score += (dv < 40.0 ? dv : 40.0) * 0.12;
            else if (key_is(k, "BUTTERFLY")) score += (dv < 5.0 ? dv : 5.0) * 0.8;
            else if (key_is(k, "AFTERFLARE")) score += (dv < 30.0 ? dv : 30.0) * 0.1;
            else if (key_is(k, "FERVOR")) score += (dv < 10.0 ? dv : 10.0) * 0.4;
            else if (key_is(k, "YAO_JOY")) score += (dv < 10.0 ? dv : 10.0) * 0.4;
            else if (key_is(k, "CARNIVAL") || key_is(k, "CARNIVAL_PLUS")) score += 3.0;
            else if (key_is(k, "EXTRA_BASIC") || key_is(k, "BEAUTY")) score += 2.0;
            else if (key_is(k, "HEARTHLORN")) score += (dv < 60.0 ? dv : 60.0) * 0.02;
            else if (key_is(k, "GEM_ENERGY") || key_is(k, "INTEREST") || key_is(k, "VIBES") || key_is(k, "ELLEN_PTS") ||
                     key_is(k, "FRAGMENT") || key_is(k, "OATH") || key_is(k, "SWORD_HEART") || key_is(k, "PATRON"))
                score += (dv < 40.0 ? dv : 40.0) * 0.08;
            Py_DECREF(k);
        }
        Py_DECREF(effs);
    }
    /* ---- 各敌方 ---- */
    for (Py_ssize_t i = 0; i < nt; i++) {
        PyObject *t = PyList_GET_ITEM(teams, i);
        if (t == me) continue;
        PyObject *a = g(t, k_alive);
        int al = a ? PyObject_IsTrue(a) : 0;
        Py_XDECREF(a);
        if (!al) continue;
        PyObject *th = g(t, k_hand);
        if (!th) { Py_DECREF(hand); bad = 1; goto done; }
        long hlen = (long)PyList_GET_SIZE(th);
        Py_DECREF(th);
        long sh = 0;
        if (team_shields_total(t, &sh) < 0) { Py_DECREF(hand); bad = 1; goto done; }
        PyObject *spv = g(t, k_sp);
        if (!spv) { Py_DECREF(hand); bad = 1; goto done; }
        long sp = PyLong_AsLong(spv);
        Py_DECREF(spv);
        score -= ((double)hlen * 1.15 + (double)sh * 0.45 + (double)sp * 0.3 + 2.5);
        if (hlen <= 1) score += 3.5;
        else if (hlen <= 2) score += 2.0;
        else if (hlen <= 4) score += 0.7;
        PyObject *effs = g(t, k_effects);
        if (!effs) { Py_DECREF(hand); bad = 1; goto done; }
        Py_ssize_t n = PyList_GET_SIZE(effs);
        for (Py_ssize_t j = 0; j < n; j++) {
            PyObject *e = PyList_GET_ITEM(effs, j);
            PyObject *k = g(e, k_key);
            PyObject *d = g(e, k_data);
            if (!k || !d) { Py_XDECREF(k); Py_XDECREF(d); Py_DECREF(effs); Py_DECREF(hand); bad = 1; goto done; }
            double dv = PyLong_AsLong(d);
            Py_DECREF(d);
            if (key_is(k, "VULN") || key_is(k, "HYS_VULN") || key_is(k, "FINALITY") || key_is(k, "PEARL_MARK"))
                score += (dv < 200.0 ? dv : 200.0) * 0.012;
            else if (key_is(k, "BASIC_VULN")) score += (dv < 100.0 ? dv : 100.0) * 0.008;
            else if (key_is(k, "HAPPY_T")) score += (dv < 3.0 ? dv : 3.0) * 0.5;
            else if (key_is(k, "KAFKA_DOT") || key_is(k, "OMEN") || key_is(k, "LOCK5") || key_is(k, "HAND_CUT")) score += 1.5;
            else if (key_is(k, "BURN_FULL")) score -= 3.0;
            Py_DECREF(k);
        }
        Py_DECREF(effs);
    }
    Py_DECREF(hand);
done:
    Py_DECREF(teams);
    if (bad) return NULL;
    return PyFloat_FromDouble(score);
}


/* ---- Game.energy_cap / energy_mode / ult_ready 与 assets.kit 的 C 版入口 ---- */
static PyObject *
fc_energy_cap(PyObject *self, PyObject *args)
{
    PyObject *game, *card;
    if (!PyArg_ParseTuple(args, "OO", &game, &card)) return NULL;
    long cap = 100;
    if (energy_cap_impl(game, card, &cap) < 0) return NULL;
    return PyLong_FromLong(cap);
}

static PyObject *
fc_energy_mode(PyObject *self, PyObject *args)
{
    PyObject *game, *card;
    if (!PyArg_ParseTuple(args, "OO", &game, &card)) return NULL;
    PyObject *kit = kit_of(game, card);
    if (!kit) return NULL;
    PyObject *v = PyDict_GetItemString(kit, "energy_mode");
    PyObject *r;
    if (v) r = Py_NewRef(v);
    else r = PyUnicode_FromString("normal");
    Py_DECREF(kit);
    return r;
}

static PyObject *
fc_ult_ready(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *card;
    if (!PyArg_ParseTuple(args, "OOO", &game, &team, &card)) return NULL;
    int r = 0;
    if (ult_ready_impl(game, team, card, &r) < 0) return NULL;
    return PyBool_FromLong(r);
}

static PyObject *
fc_kit(PyObject *self, PyObject *args)
{
    PyObject *assets, *key;
    if (!PyArg_ParseTuple(args, "OO", &assets, &key)) return NULL;
    PyObject *kits = g(assets, k_kits_str);
    if (!kits) return NULL;
    PyObject *kit = PyDict_GetItemWithError(kits, key);
    PyObject *r;
    if (kit) r = Py_NewRef(kit);
    else { if (PyErr_Occurred()) { Py_DECREF(kits); return NULL; } r = PyDict_New(); }
    Py_DECREF(kits);
    return r;
}


/* =====================================================================
 * 第五部分：ai/env.py 的目标组合 / 参数变体生成（enumerate_actions 的积木）
 * ===================================================================== */
static PyObject *
tid_tuple(PyObject *enemies, const int *idxs, int n)
{
    PyObject *t = PyTuple_New(n);
    if (!t) return NULL;
    for (int i = 0; i < n; i++) {
        PyObject *e = PyList_GetItem(enemies, idxs[i]);
        if (!e) { Py_DECREF(t); return NULL; }
        PyObject *tid = g(e, k_tid);
        if (!tid) { Py_DECREF(t); return NULL; }
        PyTuple_SET_ITEM(t, i, tid);
    }
    return t;
}

/* 缓存的前 len 个排列（itertools.permutations(range(n), k) 的字典序），最多 need 个 */
typedef struct { int n, k, count; int buf[64][4]; } PermIter;

static void
perm_init(PermIter *it, int n, int k)
{
    it->n = n; it->k = k; it->count = 0;
}

static int
perm_next(PermIter *it, int *out)
{
    /* 直接按字典序生成第 count 个排列 */
    int n = it->n, k = it->k;
    if (k < 0 || k > n) return 0;
    int total = 1;
    for (int i = 0; i < k; i++) total *= (n - i);
    if (it->count >= total) return 0;
    int idx = it->count++;
    int used[8] = {0};
    int avail[8];
    int m = n;
    for (int i = 0; i < n; i++) avail[i] = i;
    for (int i = 0; i < k; i++) {
        int block = 1;
        for (int j = i + 1; j < k; j++) block *= (n - 1 - j + 0);
        /* block = (n-i-1)! / (n-k)! */
        block = 1;
        for (int j = i + 1; j < k; j++) block *= (n - j);
        int sel = idx / block;
        idx = idx % block;
        out[i] = avail[sel];
        for (int j = sel; j < m - 1; j++) avail[j] = avail[j + 1];
        m--;
    }
    return 1;
}

/* target_combos 内部实现（game/team/needs/include_self 直接传） */
static PyObject *
target_combos_impl(PyObject *game, PyObject *team, long needs, int include_self)
{
    PyObject *enemies = alive_enemies_impl(game, team);
    if (!enemies) return NULL;
    PyObject *taunt = taunt_source_impl(game, team);
    if (!taunt) { Py_DECREF(enemies); return NULL; }
    if (taunt != Py_None) {
        PyObject *lst = PyList_New(1);
        if (!lst) { Py_DECREF(enemies); Py_DECREF(taunt); return NULL; }
        Py_INCREF(taunt);
        PyList_SET_ITEM(lst, 0, taunt);
        Py_DECREF(enemies);
        enemies = lst;
    }
    Py_DECREF(taunt);

    PyObject *pool = enemies;
    if (include_self) {
        Py_ssize_t m = PyList_GET_SIZE(enemies);
        pool = PyList_New(m + 1);
        if (!pool) { Py_DECREF(enemies); return NULL; }
        Py_INCREF(team);
        PyList_SET_ITEM(pool, 0, team);
        for (Py_ssize_t i = 0; i < m; i++) {
            PyObject *e = PyList_GET_ITEM(enemies, i);
            Py_INCREF(e);
            PyList_SET_ITEM(pool, i + 1, e);
        }
        Py_DECREF(enemies);
    }
    Py_ssize_t ne = PyList_GET_SIZE(pool);
    if (needs <= 0) {
        Py_DECREF(pool);
        PyObject *r = PyList_New(1);
        if (!r) return NULL;
        PyObject *t = PyTuple_New(0);
        if (!t) { Py_DECREF(r); return NULL; }
        PyList_SET_ITEM(r, 0, t);
        return r;
    }
    if (ne == 0) { Py_DECREF(pool); return PyList_New(0); }
    int k = (int)(needs < ne ? needs : ne);
    PyObject *out = PyList_New(0);
    if (!out) { Py_DECREF(pool); return NULL; }
    if (k == ne) {
        /* base = sorted(range(ne), key=lambda i: -len(enemies[i].hand)) */
        int idx[8];
        long keys[8];
        for (int i = 0; i < (int)ne; i++) {
            idx[i] = i;
            PyObject *e = PyList_GET_ITEM(pool, i);
            PyObject *h = g(e, k_hand);
            if (!h) { Py_DECREF(out); Py_DECREF(pool); return NULL; }
            keys[i] = -PyList_GET_SIZE(h);
            Py_DECREF(h);
        }
        /* 稳定插入排序（Python sorted 是稳定的） */
        for (int i = 1; i < (int)ne; i++) {
            int ci = idx[i], j = i - 1;
            while (j >= 0 && keys[idx[j]] > keys[ci]) { idx[j + 1] = idx[j]; j--; }
            idx[j + 1] = ci;
        }
        PyObject *oset = PySet_New(NULL);
        if (!oset) { Py_DECREF(out); Py_DECREF(pool); return NULL; }
        PyObject *t0 = tid_tuple(pool, idx, (int)ne);
        if (!t0 || PySet_Add(oset, t0) < 0) { Py_XDECREF(t0); Py_DECREF(oset); Py_DECREF(out); Py_DECREF(pool); return NULL; }
        Py_DECREF(t0);
        if (k >= 2) {
            PermIter it; perm_init(&it, (int)ne, (int)ne);
            int combo[4];
            for (int c = 0; c < 6; c++) {
                if (!perm_next(&it, combo)) break;
                PyObject *tt = tid_tuple(pool, combo, (int)ne);
                if (!tt || PySet_Add(oset, tt) < 0) { Py_XDECREF(tt); Py_DECREF(oset); Py_DECREF(out); Py_DECREF(pool); return NULL; }
                Py_DECREF(tt);
            }
        }
        /* list(out) 即遍历 set */
        PyObject *itp = PyObject_GetIter(oset);
        Py_DECREF(oset);
        if (!itp) { Py_DECREF(out); Py_DECREF(pool); return NULL; }
        PyObject *item;
        while ((item = PyIter_Next(itp))) {
            if (PyList_Append(out, item) < 0) { Py_DECREF(item); Py_DECREF(itp); Py_DECREF(out); Py_DECREF(pool); return NULL; }
            Py_DECREF(item);
        }
        Py_DECREF(itp);
        if (PyErr_Occurred()) { Py_DECREF(out); Py_DECREF(pool); return NULL; }
        Py_DECREF(pool);
        return out;
    }
    /* 部分选择 */
    PyObject *seen = PySet_New(NULL);
    if (!seen) { Py_DECREF(out); Py_DECREF(pool); return NULL; }
    PermIter it; perm_init(&it, (int)ne, k);
    int combo[4];
    int guard = 0;
    while (perm_next(&it, combo) && PyList_GET_SIZE(out) < 12 && guard++ < 1000) {
        PyObject *key = tid_tuple(pool, combo, k);
        if (!key) { Py_DECREF(seen); Py_DECREF(out); Py_DECREF(pool); return NULL; }
        int has = PySet_Contains(seen, key);
        if (has < 0) { Py_DECREF(key); Py_DECREF(seen); Py_DECREF(out); Py_DECREF(pool); return NULL; }
        if (has) { Py_DECREF(key); continue; }
        if (PySet_Add(seen, key) < 0) { Py_DECREF(key); Py_DECREF(seen); Py_DECREF(out); Py_DECREF(pool); return NULL; }
        Py_DECREF(key);
        if (PyList_Append(out, key) < 0) { Py_DECREF(key); Py_DECREF(seen); Py_DECREF(out); Py_DECREF(pool); return NULL; }
    }
    Py_DECREF(seen);
    Py_DECREF(pool);
    return out;
}

static PyObject *
fc_target_combos(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *needs_obj;
    int include_self = 0;
    if (!PyArg_ParseTuple(args, "OOO|p", &game, &team, &needs_obj, &include_self)) return NULL;
    long needs = PyLong_AsLong(needs_obj);
    if (needs == -1 && PyErr_Occurred()) return NULL;
    return target_combos_impl(game, team, needs, include_self);
}

/* _choices_variants(sd) -> list[tuple[int]] */
static PyObject *
fc_choices_variants(PyObject *self, PyObject *args)
{
    PyObject *sd;
    if (!PyArg_ParseTuple(args, "O", &sd)) return NULL;
    PyObject *arg_defs = PyDict_GetItemString(sd, "args");
    PyObject *empty = PyTuple_New(0);
    if (!empty) return NULL;
    if (!arg_defs || arg_defs == Py_None) {
        PyObject *r = PyList_New(1);
        PyList_SET_ITEM(r, 0, empty);
        return r;
    }
    Py_ssize_t nd = PyList_Check(arg_defs) ? PyList_GET_SIZE(arg_defs) : 0;
    if (nd == 0) {
        PyObject *r = PyList_New(1);
        PyList_SET_ITEM(r, 0, empty);
        return r;
    }
    PyObject **lists = (PyObject **)PyMem_Malloc(sizeof(PyObject *) * nd);
    if (!lists) { Py_DECREF(empty); return PyErr_NoMemory(); }
    for (Py_ssize_t i = 0; i < nd; i++) {
        PyObject *a = PyList_GET_ITEM(arg_defs, i);
        PyObject *ch = PyDict_GetItemString(a, "choices");
        PyObject *lst = PyList_New(0);
        if (!lst) goto fail;
        lists[i] = lst;
        if (ch && ch != Py_None && PyObject_IsTrue(ch)) {
            PyObject *it = PyObject_GetIter(ch);
            if (!it) goto fail;
            PyObject *v;
            while ((v = PyIter_Next(it))) {
                PyObject *iv = PyNumber_Long(v);
                Py_DECREF(v);
                if (!iv) { Py_DECREF(it); goto fail; }
                if (PyList_Append(lst, iv) < 0) { Py_DECREF(iv); Py_DECREF(it); goto fail; }
                Py_DECREF(iv);
            }
            Py_DECREF(it);
            if (PyErr_Occurred()) goto fail;
        } else {
            long lo = 0, hi = 0;
            PyObject *omot = PyDict_GetItemString(a, "min");
            if (omot && omot != Py_None) lo = PyLong_AsLong(omot);
            if (PyErr_Occurred()) goto fail;
            PyObject *omax = PyDict_GetItemString(a, "max");
            if (omax && omax != Py_None) hi = PyLong_AsLong(omax);
            else hi = lo;
            if (PyErr_Occurred()) goto fail;
            for (long v = lo; v <= hi; v++) {
                PyObject *iv = PyLong_FromLong(v);
                if (!iv || PyList_Append(lst, iv) < 0) { Py_XDECREF(iv); goto fail; }
                Py_DECREF(iv);
            }
        }
    }
    /* itertools.product(*lists) 顺序：最后一个列表变化最快 */
    {
        PyObject *out = PyList_New(0);
        if (!out) goto fail;
        /* 判断是否存在空列表 */
        int any_empty = 0;
        for (Py_ssize_t i = 0; i < nd; i++)
            if (PyList_GET_SIZE(lists[i]) == 0) any_empty = 1;
        if (any_empty) {
            PyList_Append(out, empty);
            for (Py_ssize_t i = 0; i < nd; i++) Py_DECREF(lists[i]);
            PyMem_Free(lists);
            Py_DECREF(empty);
            return out;
        }
        Py_ssize_t *pos = (Py_ssize_t *)PyMem_Calloc(nd, sizeof(Py_ssize_t));
        if (!pos) { Py_DECREF(out); goto fail; }
        for (;;) {
            PyObject *t = PyTuple_New(nd);
            if (!t) { PyMem_Free(pos); Py_DECREF(out); goto fail; }
            for (Py_ssize_t i = 0; i < nd; i++) {
                PyObject *v = PyList_GET_ITEM(lists[i], pos[i]);
                Py_INCREF(v);
                PyTuple_SET_ITEM(t, i, v);
            }
            if (PyList_Append(out, t) < 0) { Py_DECREF(t); PyMem_Free(pos); Py_DECREF(out); goto fail; }
            Py_DECREF(t);
            Py_ssize_t j = nd - 1;
            while (j >= 0) {
                pos[j]++;
                if (pos[j] < PyList_GET_SIZE(lists[j])) break;
                pos[j] = 0;
                j--;
            }
            if (j < 0) break;
        }
        PyMem_Free(pos);
        for (Py_ssize_t i = 0; i < nd; i++) Py_DECREF(lists[i]);
        PyMem_Free(lists);
        Py_DECREF(empty);
        if (PyList_GET_SIZE(out) == 0) { Py_DECREF(out); PyObject *r = PyList_New(1); Py_INCREF(empty); PyList_SET_ITEM(r, 0, empty); return r; }
        return out;
    }
fail:
    Py_DECREF(empty);
    return NULL;
}

/* energy_options(team) -> list[int] */
static PyObject *
fc_energy_options(PyObject *self, PyObject *args)
{
    PyObject *team;
    if (!PyArg_ParseTuple(args, "O", &team)) return NULL;
    PyObject *se = g(team, k_strange_energy);
    if (!se) return NULL;
    long mx = PyLong_AsLong(se) + 1;
    Py_DECREF(se);
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    if (mx <= 12) {
        for (long i = 0; i <= mx; i++) {
            PyObject *v = PyLong_FromLong(i);
            if (!v || PyList_Append(out, v) < 0) { Py_XDECREF(v); Py_DECREF(out); return NULL; }
            Py_DECREF(v);
        }
    } else {
        long base[] = {0, 1, 2, 3, 4, 5, 6, 8, 10, 12};
        for (int i = 0; i < 10; i++) {
            PyObject *v = PyLong_FromLong(base[i]);
            if (!v || PyList_Append(out, v) < 0) { Py_XDECREF(v); Py_DECREF(out); return NULL; }
            Py_DECREF(v);
        }
        PyObject *v = PyLong_FromLong(mx);
        if (!v || PyList_Append(out, v) < 0) { Py_XDECREF(v); Py_DECREF(out); return NULL; }
        Py_DECREF(v);
    }
    return out;
}


static PyObject *
tuple_concat(PyObject *a, PyObject *b)
{
    /* a + b：两个 tuple 拼接 */
    Py_ssize_t na = PyTuple_GET_SIZE(a), nb = PyTuple_GET_SIZE(b);
    PyObject *t = PyTuple_New(na + nb);
    if (!t) return NULL;
    for (Py_ssize_t i = 0; i < na; i++) { PyObject *v = PyTuple_GET_ITEM(a, i); Py_INCREF(v); PyTuple_SET_ITEM(t, i, v); }
    for (Py_ssize_t i = 0; i < nb; i++) { PyObject *v = PyTuple_GET_ITEM(b, i); Py_INCREF(v); PyTuple_SET_ITEM(t, na + i, v); }
    return t;
}

static PyObject *
zeros_tuple(long n)
{
    PyObject *t = PyTuple_New(n);
    if (!t) return NULL;
    for (long i = 0; i < n; i++) {
        PyObject *z = PyLong_FromLong(0);
        if (!z) { Py_DECREF(t); return NULL; }
        PyTuple_SET_ITEM(t, i, z);
    }
    return t;
}

/* 把 list[int] 变 tuple[int] */
static PyObject *
intlist_to_tuple(PyObject *lst)
{
    Py_ssize_t n = PyList_GET_SIZE(lst);
    PyObject *t = PyTuple_New(n);
    if (!t) return NULL;
    for (Py_ssize_t i = 0; i < n; i++) { PyObject *v = PyList_GET_ITEM(lst, i); Py_INCREF(v); PyTuple_SET_ITEM(t, i, v); }
    return t;
}

/* _alloc_variants(game, team, card, sd, targets, base_args) -> list[tuple] */
static PyObject *
fc_alloc_variants(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *card, *sd, *targets, *base_args;
    if (!PyArg_ParseTuple(args, "OOOOOO", &game, &team, &card, &sd, &targets, &base_args)) return NULL;
    PyObject *alloc = PyDict_GetItemString(sd, "alloc");
    if (!alloc || alloc == Py_None || !PyObject_IsTrue(alloc)) {
        PyObject *r = PyList_New(1);
        if (!r) return NULL;
        Py_INCREF(base_args);
        PyList_SET_ITEM(r, 0, base_args);
        return r;
    }
    /* total = game._alloc_total(alloc, team, card, list(base_args)) */
    PyObject *blist = PySequence_List(base_args);
    if (!blist) return NULL;
    PyObject *total_obj = PyObject_CallMethod(game, "_alloc_total", "OOOO", alloc, team, card, blist);
    Py_DECREF(blist);
    if (!total_obj) return NULL;
    long total = PyLong_AsLong(total_obj);
    Py_DECREF(total_obj);
    long slots = 3;
    PyObject *so = PyDict_GetItemString(alloc, "slots");
    if (so && so != Py_None) { slots = PyLong_AsLong(so); if (PyErr_Occurred()) return NULL; }
    long ntgt = (long)PyList_GET_SIZE(targets);
    long k = slots < ntgt ? slots : ntgt;
    if (k < 0) k = 0;
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    if (total <= 0) {
        PyObject *z = zeros_tuple(slots);
        if (!z) { Py_DECREF(out); return NULL; }
        PyObject *v = tuple_concat(base_args, z);
        Py_DECREF(z);
        if (!v) { Py_DECREF(out); return NULL; }
        PyList_Append(out, v);
        Py_DECREF(v);
        return out;
    }
    PyObject *variants = PyList_New(0);
    if (!variants) { Py_DECREF(out); return NULL; }
    /* add(v: list[int]) -> 转 tuple + 补 0 到 slots 长度，去重 */
    #define ADD_VARIANT_FROM_LIST(lst) do { \
        PyObject *tv_ = intlist_to_tuple(lst); \
        if (!tv_) goto failv; \
        Py_ssize_t len_ = PyTuple_GET_SIZE(tv_); \
        if (len_ < slots) { \
            PyObject *z_ = zeros_tuple(slots - len_); \
            if (!z_) { Py_DECREF(tv_); goto failv; } \
            PyObject *c_ = tuple_concat(tv_, z_); \
            Py_DECREF(tv_); Py_DECREF(z_); \
            if (!c_) goto failv; \
            tv_ = c_; \
        } \
        int has_ = PySequence_Contains(variants, tv_); \
        if (has_ < 0) { Py_DECREF(tv_); goto failv; } \
        if (!has_ && PyList_Append(variants, tv_) < 0) { Py_DECREF(tv_); goto failv; } \
        Py_DECREF(tv_); \
    } while (0)
    if (k == 0) {
        PyObject *l = PyList_New(1);
        if (!l) goto failv;
        PyObject *v = PyLong_FromLong(total);
        if (!v) { Py_DECREF(l); goto failv; }
        PyList_SET_ITEM(l, 0, v);
        ADD_VARIANT_FROM_LIST(l);
        Py_DECREF(l);
        goto finish;
    }
    {
        /* 1) 全给 T1 */
        PyObject *l = PyList_New(k);
        if (!l) goto failv;
        PyObject *t0 = PyLong_FromLong(total);
        if (!t0) { Py_DECREF(l); goto failv; }
        PyList_SET_ITEM(l, 0, t0);
        for (long i = 1; i < k; i++) { PyObject *z = PyLong_FromLong(0); if (!z) { Py_DECREF(l); goto failv; } PyList_SET_ITEM(l, i, z); }
        ADD_VARIANT_FROM_LIST(l);
        Py_DECREF(l);
    }
    {
        /* 2) 尽量均分 */
        PyObject *l = PyList_New(k);
        if (!l) goto failv;
        long base = total / k, rem = total % k;
        for (long i = 0; i < k; i++) { PyObject *v = PyLong_FromLong(base + (i < rem ? 1 : 0)); if (!v) { Py_DECREF(l); goto failv; } PyList_SET_ITEM(l, i, v); }
        ADD_VARIANT_FROM_LIST(l);
        Py_DECREF(l);
    }
    if (k >= 2) {
        /* 3) 一半给 T1，其余均分 */
        long half = total / 2, rest = total - half, k1 = k - 1;
        PyObject *l = PyList_New(k);
        if (!l) goto failv;
        PyObject *v0 = PyLong_FromLong(half);
        if (!v0) { Py_DECREF(l); goto failv; }
        PyList_SET_ITEM(l, 0, v0);
        long b2 = rest / k1, r2 = rest % k1;
        for (long i = 0; i < k1; i++) { PyObject *v = PyLong_FromLong(b2 + (i < r2 ? 1 : 0)); if (!v) { Py_DECREF(l); goto failv; } PyList_SET_ITEM(l, i + 1, v); }
        ADD_VARIANT_FROM_LIST(l);
        Py_DECREF(l);
        /* 4) 按手牌数加权 */
        long *hands = (long *)PyMem_Malloc(sizeof(long) * k);
        if (!hands) goto failv;
        long hs = 0;
        for (long i = 0; i < k; i++) {
            PyObject *t = PyList_GetItem(targets, i);
            if (!t) { PyMem_Free(hands); goto failv; }
            PyObject *h = g(t, k_hand);
            if (!h) { PyMem_Free(hands); goto failv; }
            long hl = (long)PyList_GET_SIZE(h);
            Py_DECREF(h);
            if (hl < 1) hl = 1;
            hands[i] = hl; hs += hl;
        }
        PyObject *w = PyList_New(k);
        if (!w) { PyMem_Free(hands); goto failv; }
        long ws = 0;
        for (long i = 0; i < k; i++) {
            long wi = total * hands[i] / hs;
            ws += wi;
            PyObject *v = PyLong_FromLong(wi);
            if (!v) { Py_DECREF(w); PyMem_Free(hands); goto failv; }
            PyList_SET_ITEM(w, i, v);
        }
        PyObject *v0w = PyLong_FromLong(total - ws);
        if (!v0w) { Py_DECREF(w); PyMem_Free(hands); goto failv; }
        /* w[0] += total - sum(w) */
        PyObject *old0 = PyList_GET_ITEM(w, 0);
        PyObject *new0 = PyNumber_Add(old0, v0w);
        Py_DECREF(v0w);
        if (!new0) { Py_DECREF(w); PyMem_Free(hands); goto failv; }
        Py_DECREF(old0);
        PyList_SET_ITEM(w, 0, new0);
        PyMem_Free(hands);
        ADD_VARIANT_FROM_LIST(w);
        Py_DECREF(w);
    }
finish:
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(variants); i++) {
        PyObject *v = PyList_GET_ITEM(variants, i);
        PyObject *c = tuple_concat(base_args, v);
        if (!c) goto failv;
        if (PyList_Append(out, c) < 0) { Py_DECREF(c); goto failv; }
        Py_DECREF(c);
    }
    Py_DECREF(variants);
    return out;
failv:
    Py_XDECREF(variants);
    Py_DECREF(out);
    return NULL;
}

/* action_args_variants(game, team, card, sd, targets) -> list[tuple] */
static PyObject *
fc_action_args_variants(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *card, *sd, *targets;
    if (!PyArg_ParseTuple(args, "OOOOO", &game, &team, &card, &sd, &targets)) return NULL;
    PyObject *sd_args = PyTuple_Pack(1, sd);
    if (!sd_args) return NULL;
    PyObject *bases = fc_choices_variants(self, sd_args);
    Py_DECREF(sd_args);
    if (!bases) return NULL;
    PyObject *out = PyList_New(0);
    if (!out) { Py_DECREF(bases); return NULL; }
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(bases); i++) {
        PyObject *base = PyList_GET_ITEM(bases, i);
        PyObject *av_args = PyTuple_Pack(6, game, team, card, sd, targets, base);
        if (!av_args) { Py_DECREF(bases); Py_DECREF(out); return NULL; }
        PyObject *av = fc_alloc_variants(self, av_args);
        Py_DECREF(av_args);
        if (!av) { Py_DECREF(bases); Py_DECREF(out); return NULL; }
        for (Py_ssize_t j = 0; j < PyList_GET_SIZE(av); j++) {
            PyObject *v = PyList_GET_ITEM(av, j);
            int has = PySequence_Contains(out, v);
            if (has < 0) { Py_DECREF(av); Py_DECREF(bases); Py_DECREF(out); return NULL; }
            if (!has && PyList_Append(out, v) < 0) { Py_DECREF(av); Py_DECREF(bases); Py_DECREF(out); return NULL; }
        }
        Py_DECREF(av);
    }
    Py_DECREF(bases);
    return out;
}



/* seq 中包含 obj 吗？等价于 list.__contains__（先指针比较再 ==）
 * 对 Card 做安全剪枝：__eq__ 第一字段是 uid，uid 不同（且都是普通 int）必然不等。 */
static PyObject *g_card_type = NULL;

static int card_uid_ne(PyObject *a, PyObject *b)
{
    if (g_card_type == NULL || Py_TYPE(a) != (PyTypeObject *)g_card_type || Py_TYPE(b) != (PyTypeObject *)g_card_type)
        return 0;
    PyObject *ua = PyObject_GetAttr(a, k_uid);
    if (!ua) { PyErr_Clear(); return 0; }
    PyObject *ub = PyObject_GetAttr(b, k_uid);
    if (!ub) { Py_DECREF(ua); PyErr_Clear(); return 0; }
    int ne = 0;
    if (PyLong_CheckExact(ua) && PyLong_CheckExact(ub)) {
        int eq = PyObject_RichCompareBool(ua, ub, Py_EQ);
        if (eq == 0) ne = 1;
        else if (eq < 0) PyErr_Clear();
    }
    Py_DECREF(ua); Py_DECREF(ub);
    return ne;
}

static PyObject *fc_set_card_type(PyObject *self, PyObject *args)
{
    PyObject *t;
    if (!PyArg_ParseTuple(args, "O", &t)) return NULL;
    Py_XDECREF(g_card_type);
    g_card_type = t;
    Py_INCREF(t);
    Py_RETURN_NONE;
}

static int
list_contains_impl(PyObject *seq, PyObject *obj)
{
    if (!PyList_Check(seq))
        return PySequence_Contains(seq, obj);
    Py_ssize_t n = PyList_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *it = PyList_GET_ITEM(seq, i);
        if (it == obj)
            return 1;
        if (card_uid_ne(it, obj))
            continue;
        int r = PyObject_RichCompareBool(it, obj, Py_EQ);
        if (r < 0)
            return -1;
        if (r)
            return 1;
    }
    return 0;
}

static PyObject *fc_list_contains(PyObject *self, PyObject *args)
{
    PyObject *seq, *obj;
    if (!PyArg_ParseTuple(args, "OO", &seq, &obj))
        return NULL;
    int r = list_contains_impl(seq, obj);
    if (r < 0) return NULL;
    return PyBool_FromLong(r);
}

/* Card.__eq__ 的 C 版：字段顺序与 dataclass 生成的 __eq__ 完全相同 */
static PyObject *fc_card_eq(PyObject *self, PyObject *args)
{
    PyObject *a, *b;
    if (!PyArg_ParseTuple(args, "OO", &a, &b))
        return NULL;
    if (Py_TYPE(a) != Py_TYPE(b))
        Py_RETURN_NOTIMPLEMENTED;
    if (a == b)
        Py_RETURN_TRUE;
    PyObject *keys[15] = {k_uid, k_key, k_name, k_elem, k_path, k_stars, k_energy, k_mem,
                          k_basic_used, k_skill_used, k_extra_basic, k_extra_basic_bonus,
                          k_cooldowns, k_action_count, k_alive};
    for (int i = 0; i < 15; i++) {
        PyObject *va = PyObject_GetAttr(a, keys[i]);
        if (!va)
            return NULL;
        PyObject *vb = PyObject_GetAttr(b, keys[i]);
        if (!vb) { Py_DECREF(va); return NULL; }
        int r = PyObject_RichCompareBool(va, vb, Py_EQ);
        Py_DECREF(va); Py_DECREF(vb);
        if (r < 0)
            return NULL;
        if (!r)
            Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}


/* =====================================================================
 * 第四部分：技能枚举（skill_options / basic_option / recast_options）
 * ===================================================================== */
static PyObject *s_skills, *s_kind, *s_skill, *s_enhanced_skill, *s_sp_cost, *s_uses_per_turn,
    *s_LOCK5, *s_FORM, *s_silverwolf999, *s_enhanced_basic, *s_basic, *s_standard,
    *s_requires_effect, *s_blocked_by_effect, *s_requires_effect_min, *s_effect, *s_min, *s_JUNGONG;
static PyObject *m_zero, *m_one, *m_two, *m_three, *m_five, *m_six;

static int
req_ok_impl(PyObject *team, PyObject *sd)
{
    if (!PyDict_Check(sd)) {
        PyErr_SetString(PyExc_AttributeError, "sd.get");
        return -1;
    }
    PyObject *req = PyDict_GetItemWithError(sd, s_requires_effect);
    if (!req && PyErr_Occurred()) return -1;
    if (req) {
        int t = PyObject_IsTrue(req);
        if (t < 0) return -1;
        if (t) {
            int has = 0;
            if (team_has_eff_key(team, req, &has) < 0) return -1;
            if (!has) return 0;
        }
    }
    PyObject *blk = PyDict_GetItemWithError(sd, s_blocked_by_effect);
    if (!blk && PyErr_Occurred()) return -1;
    if (blk) {
        int t = PyObject_IsTrue(blk);
        if (t < 0) return -1;
        if (t) {
            int has = 0;
            if (team_has_eff_key(team, blk, &has) < 0) return -1;
            if (has) return 0;
        }
    }
    PyObject *mn = PyDict_GetItemWithError(sd, s_requires_effect_min);
    if (!mn && PyErr_Occurred()) return -1;
    if (mn) {
        int t = PyObject_IsTrue(mn);
        if (t < 0) return -1;
        if (t) {
            if (!PyDict_Check(mn)) { PyErr_SetString(PyExc_TypeError, "requires_effect_min"); return -1; }
            PyObject *eff = PyDict_GetItemWithError(mn, s_effect);
            if (!eff && PyErr_Occurred()) return -1;
            if (!eff) { PyErr_SetObject(PyExc_KeyError, s_effect); return -1; }
            PyObject *mnv = PyDict_GetItemWithError(mn, s_min);
            if (!mnv && PyErr_Occurred()) return -1;
            if (!mnv) { PyErr_SetObject(PyExc_KeyError, s_min); return -1; }
            long sv = 0;
            if (team_eff_sum(team, eff, &sv) < 0) return -1;
            PyObject *lv = PyNumber_Long(mnv);
            if (!lv) return -1;
            long mv = PyLong_AsLong(lv);
            Py_DECREF(lv);
            if (mv == -1 && PyErr_Occurred()) return -1;
            if (sv < mv) return 0;
        }
    }
    return 1;
}

/* 等价于 Game._form_tier(team)：第一个 key == "FORM" 的效果的 int(data)，没有则 0 */
static int
form_tier_impl(PyObject *team, long *out)
{
    PyObject *effs = eff_list_of(team);
    if (!effs) return -1;
    long r = 0;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) { Py_DECREF(effs); return -1; }
        int hit = (k == s_FORM) ? 1 : (PyUnicode_Check(k) && PyUnicode_Check(s_FORM) &&
                                       PyUnicode_Compare(k, s_FORM) == 0);
        Py_DECREF(k);
        if (hit) {
            PyObject *d = g(e, k_data);
            if (!d) { Py_DECREF(effs); return -1; }
            PyObject *lv = PyNumber_Long(d);
            Py_DECREF(d);
            if (!lv) { Py_DECREF(effs); return -1; }
            r = PyLong_AsLong(lv);
            Py_DECREF(lv);
            if (r == -1 && PyErr_Occurred()) { Py_DECREF(effs); return -1; }
            Py_DECREF(effs);
            *out = r;
            return 0;
        }
    }
    Py_DECREF(effs);
    *out = r;
    return 0;
}

static PyObject *
skill_options_impl(PyObject *game, PyObject *team, PyObject *card, int recast)
{
    PyObject *kit = NULL, *out = NULL, *skills = NULL;
    PyObject *st = NULL, *cd = NULL, *spv = NULL, *ck = NULL, *su = NULL, *ul = NULL, *tup = NULL;
    PyObject *upl = NULL, *ret = NULL;
    Py_ssize_t pos = 0;
    PyObject *name, *sd;

    kit = kit_of(game, card);
    if (!kit) return NULL;
    out = PyList_New(0);
    if (!out) goto done;
    if (kit != Py_None) {
        skills = PyDict_GetItemWithError(kit, s_skills);
        if (!skills && PyErr_Occurred()) goto done;
    }
    st = g(card, k_stars);
    if (!st) goto done;
    {
        int ge5 = PyObject_RichCompareBool(st, m_five, Py_GE);
        if (ge5 < 0) goto done;
        if (ge5) {
            int has = 0;
            if (team_has_eff_key(team, s_LOCK5, &has) < 0) goto done;
            if (has) { ret = out; out = NULL; goto done; }
        }
    }
    if (!skills || !PyDict_Check(skills)) { ret = out; out = NULL; goto done; }
    while (PyDict_Next(skills, &pos, &name, &sd)) {
        if (!PyDict_Check(sd)) { PyErr_SetString(PyExc_AttributeError, "sd.get"); goto done; }
        PyObject *kind = PyDict_GetItemWithError(sd, s_kind);
        if (!kind && PyErr_Occurred()) goto done;
        if (!kind) continue;
        {
            int e1 = (kind == s_skill) ? 1 : PyObject_RichCompareBool(kind, s_skill, Py_EQ);
            if (e1 < 0) goto done;
            if (!e1) {
                int e2 = (kind == s_enhanced_skill) ? 1 : PyObject_RichCompareBool(kind, s_enhanced_skill, Py_EQ);
                if (e2 < 0) goto done;
                if (!e2) continue;
            }
        }
        {
            int rq = req_ok_impl(team, sd);
            if (rq < 0) goto done;
            if (!rq) continue;
        }
        if (!recast) {
            cd = g(card, k_cooldowns);
            if (!cd) goto done;
            PyObject *cv = PyDict_GetItemWithError(cd, name);
            if (!cv && PyErr_Occurred()) { Py_DECREF(cd); cd = NULL; goto done; }
            int gt = 0;
            if (cv) {
                gt = PyObject_RichCompareBool(cv, m_zero, Py_GT);
                if (gt < 0) { Py_DECREF(cd); cd = NULL; goto done; }
            }
            Py_CLEAR(cd);
            if (gt) continue;
        }
        {
            PyObject *cost = PyDict_GetItemWithError(sd, s_sp_cost);
            if (!cost && PyErr_Occurred()) goto done;
            PyObject *minc;
            if (!cost) minc = m_one;
            else if (PyList_Check(cost)) {
                Py_ssize_t cn = PyList_GET_SIZE(cost);
                if (cn == 0) { PyErr_SetString(PyExc_ValueError, "min() arg is an empty sequence"); goto done; }
                minc = PyList_GET_ITEM(cost, 0);
                for (Py_ssize_t ci = 1; ci < cn; ci++) {
                    PyObject *it = PyList_GET_ITEM(cost, ci);
                    int lt = PyObject_RichCompareBool(it, minc, Py_LT);
                    if (lt < 0) goto done;
                    if (lt) minc = it;
                }
            } else minc = cost;
            spv = g(team, k_sp);
            if (!spv) goto done;
            int lt = PyObject_RichCompareBool(spv, minc, Py_LT);
            Py_CLEAR(spv);
            if (lt < 0) goto done;
            if (lt) continue;
        }
        long uses = 1;
        {
            PyObject *upt = PyDict_GetItemWithError(sd, s_uses_per_turn);
            if (!upt && PyErr_Occurred()) goto done;
            if (upt) {
                upl = PyNumber_Long(upt);
                if (!upl) goto done;
                uses = PyLong_AsLong(upl);
                Py_CLEAR(upl);
                if (uses == -1 && PyErr_Occurred()) goto done;
            }
        }
        ck = g(card, k_key);
        if (!ck) goto done;
        int is_sw = (ck == s_silverwolf999) ? 1 : PyObject_RichCompareBool(ck, s_silverwolf999, Py_EQ);
        Py_CLEAR(ck);
        if (is_sw < 0) goto done;
        if (is_sw) {
            int is_skill_name = (name == s_skill) ? 1 : PyObject_RichCompareBool(name, s_skill, Py_EQ);
            if (is_skill_name < 0) goto done;
            if (is_skill_name) {
                int has_form = 0;
                if (team_has_eff_key(team, s_FORM, &has_form) < 0) goto done;
                if (has_form) {
                    long tier = 0;
                    if (form_tier_impl(team, &tier) < 0) goto done;
                    if (tier >= 2) uses = 3;
                }
            }
        }
        if (!recast) {
            su = g(card, k_skill_used);
            if (!su) goto done;
            ul = PyLong_FromLong(uses);
            if (!ul) goto done;
            int ge = PyObject_RichCompareBool(su, ul, Py_GE);
            Py_CLEAR(su); Py_CLEAR(ul);
            if (ge < 0) goto done;
            if (ge) continue;
        }
        tup = PyTuple_Pack(2, name, sd);
        if (!tup) goto done;
        if (PyList_Append(out, tup) < 0) goto done;
        Py_CLEAR(tup);
    }
    ret = out; out = NULL;
done:
    Py_XDECREF(kit); Py_XDECREF(out); Py_XDECREF(st); Py_XDECREF(cd); Py_XDECREF(spv);
    Py_XDECREF(ck); Py_XDECREF(su); Py_XDECREF(ul); Py_XDECREF(tup); Py_XDECREF(upl);
    return ret;
}

static PyObject *
basic_option_impl(PyObject *game, PyObject *team, PyObject *card)
{
    PyObject *kit = NULL, *ret = NULL, *st = NULL, *ck = NULL, *eb = NULL, *bu = NULL, *tb = NULL;
    PyObject *skills = NULL, *assets = NULL, *standard = NULL;
    kit = kit_of(game, card);
    if (!kit) return NULL;
    st = g(card, k_stars);
    if (!st) goto done;
    {
        int ge5 = PyObject_RichCompareBool(st, m_five, Py_GE);
        if (ge5 < 0) goto done;
        if (ge5) {
            int has = 0;
            if (team_has_eff_key(team, s_LOCK5, &has) < 0) goto done;
            if (has) { Py_INCREF(Py_None); ret = Py_None; goto done; }
        }
    }
    ck = g(card, k_key);
    if (!ck) goto done;
    int is_sw = (ck == s_silverwolf999) ? 1 : PyObject_RichCompareBool(ck, s_silverwolf999, Py_EQ);
    if (is_sw < 0) goto done;
    long limit = 1;
    if (is_sw) {
        int has_form = 0;
        if (team_has_eff_key(team, s_FORM, &has_form) < 0) goto done;
        if (has_form) {
            long tier = 0;
            if (form_tier_impl(team, &tier) < 0) goto done;
            if (tier >= 2) limit = 2;
        }
    }
    eb = g(card, k_extra_basic);
    if (!eb) goto done;
    bu = g(card, k_basic_used);
    if (!bu) goto done;
    {
        int eb_pos = PyObject_RichCompareBool(eb, m_zero, Py_GT);
        if (eb_pos < 0) goto done;
        if (!eb_pos) {
            PyObject *lim = (limit == 2) ? m_two : m_one;
            int bu_ge = PyObject_RichCompareBool(bu, lim, Py_GE);
            if (bu_ge < 0) goto done;
            if (bu_ge) { Py_INCREF(Py_None); ret = Py_None; goto done; }
        }
    }
    tb = g(team, k_turn_basics);
    if (!tb) goto done;
    {
        int tb_ge1 = PyObject_RichCompareBool(tb, m_one, Py_GE);
        if (tb_ge1 < 0) goto done;
        if (tb_ge1) {
            int eb_le0 = PyObject_RichCompareBool(eb, m_zero, Py_LE);
            if (eb_le0 < 0) goto done;
            if (eb_le0) {
                int exc = 0;
                if (is_sw && limit >= 2) {
                    int bu_ge1 = PyObject_RichCompareBool(bu, m_one, Py_GE);
                    if (bu_ge1 < 0) goto done;
                    exc = bu_ge1;
                }
                if (!exc) { Py_INCREF(Py_None); ret = Py_None; goto done; }
            }
        }
    }
    if (kit != Py_None) {
        skills = PyDict_GetItemWithError(kit, s_skills);
        if (!skills && PyErr_Occurred()) goto done;
    }
    if (skills && PyDict_Check(skills)) {
        int has_eb = PyDict_Contains(skills, s_enhanced_basic);
        if (has_eb < 0) goto done;
        if (has_eb) {
            PyObject *esd = PyDict_GetItemWithError(skills, s_enhanced_basic);
            if (!esd && PyErr_Occurred()) goto done;
            int ok = req_ok_impl(team, esd);
            if (ok < 0) goto done;
            if (ok) { Py_INCREF(esd); ret = esd; goto done; }
        }
        PyObject *bsd = PyDict_GetItemWithError(skills, s_basic);
        if (!bsd && PyErr_Occurred()) goto done;
        if (bsd) {
            int t = PyObject_IsTrue(bsd);
            if (t < 0) goto done;
            if (t) { Py_INCREF(bsd); ret = bsd; goto done; }
        }
    }
    assets = PyObject_GetAttrString(game, "assets");
    if (!assets) goto done;
    standard = PyObject_GetAttrString(assets, "standard");
    if (!standard) goto done;
    if (!PyDict_Check(standard)) { PyErr_SetString(PyExc_TypeError, "standard"); goto done; }
    {
        PyObject *sb = PyDict_GetItemWithError(standard, s_basic);
        if (!sb) {
            if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, s_basic);
            goto done;
        }
        Py_INCREF(sb);
        ret = sb;
    }
done:
    Py_XDECREF(kit); Py_XDECREF(st); Py_XDECREF(ck); Py_XDECREF(eb); Py_XDECREF(bu); Py_XDECREF(tb);
    Py_XDECREF(assets); Py_XDECREF(standard);
    return ret;
}

static PyObject *
recast_options_impl(PyObject *game, PyObject *team)
{
    long s = 0;
    if (team_eff_sum(team, s_JUNGONG, &s) < 0) return NULL;
    if (s < 6) return PyList_New(0);
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    PyObject *hand = g(team, k_hand);
    if (!hand) { Py_DECREF(out); return NULL; }
    if (PyList_Check(hand)) {
        Py_ssize_t n = PyList_GET_SIZE(hand);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *c = PyList_GET_ITEM(hand, i);
            PyObject *su = g(c, k_skill_used);
            if (!su) { Py_DECREF(hand); Py_DECREF(out); return NULL; }
            int le0 = PyObject_RichCompareBool(su, m_zero, Py_LE);
            Py_DECREF(su);
            if (le0 < 0) { Py_DECREF(hand); Py_DECREF(out); return NULL; }
            if (le0) continue;
            PyObject *opts = skill_options_impl(game, team, c, 1);
            if (!opts) { Py_DECREF(hand); Py_DECREF(out); return NULL; }
            Py_ssize_t m = PyList_GET_SIZE(opts);
            for (Py_ssize_t j = 0; j < m; j++) {
                PyObject *t = PyList_GET_ITEM(opts, j);
                PyObject *item = PyTuple_Pack(3, c, PyTuple_GET_ITEM(t, 0), PyTuple_GET_ITEM(t, 1));
                if (!item) { Py_DECREF(opts); Py_DECREF(hand); Py_DECREF(out); return NULL; }
                int rc = PyList_Append(out, item);
                Py_DECREF(item);
                if (rc < 0) { Py_DECREF(opts); Py_DECREF(hand); Py_DECREF(out); return NULL; }
            }
            Py_DECREF(opts);
        }
    }
    Py_DECREF(hand);
    return out;
}

static PyObject *fc_skill_options(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *card; int recast = 0;
    if (!PyArg_ParseTuple(args, "OOO|p", &game, &team, &card, &recast)) return NULL;
    return skill_options_impl(game, team, card, recast);
}

static PyObject *fc_basic_option(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *card;
    if (!PyArg_ParseTuple(args, "OOO", &game, &team, &card)) return NULL;
    return basic_option_impl(game, team, card);
}

static PyObject *fc_recast_options(PyObject *self, PyObject *args)
{
    PyObject *game, *team;
    if (!PyArg_ParseTuple(args, "OO", &game, &team)) return NULL;
    return recast_options_impl(game, team);
}


/* =====================================================================
 * 第五部分：ai/baselines.py static_score 的 C 版（浮点运算顺序与 Python 完全一致）
 * ===================================================================== */
static PyObject *s_skill_name, *s_targets, *s_use_energy, *s_ult;

static PyObject *
team_by_tid_impl(PyObject *game, PyObject *tid)
{
    PyObject *teams = g(game, k_teams);
    if (!teams) return NULL;
    Py_ssize_t n = PyList_Check(teams) ? PyList_GET_SIZE(teams) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PyList_GET_ITEM(teams, i);
        PyObject *tv = g(t, k_tid);
        if (!tv) { Py_DECREF(teams); return NULL; }
        int eq = (tv == tid) ? 1 : PyObject_RichCompareBool(tv, tid, Py_EQ);
        Py_DECREF(tv);
        if (eq < 0) { Py_DECREF(teams); return NULL; }
        if (eq) {
            Py_INCREF(t);
            Py_DECREF(teams);
            return t;
        }
    }
    Py_DECREF(teams);
    Py_RETURN_NONE;
}

static int
team_shield_total_impl(PyObject *t, long *out)
{
    PyObject *sh = g(t, k_shields);
    if (!sh) return -1;
    long tot = 0;
    Py_ssize_t n = PyList_Check(sh) ? PyList_GET_SIZE(sh) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *a = g(PyList_GET_ITEM(sh, i), k_amount);
        if (!a) { Py_DECREF(sh); return -1; }
        tot += PyLong_AsLong(a);
        Py_DECREF(a);
        if (PyErr_Occurred()) { Py_DECREF(sh); return -1; }
    }
    Py_DECREF(sh);
    *out = tot;
    return 0;
}

static PyObject *
static_score_impl(PyObject *game, PyObject *team, PyObject *act)
{
    double s = 1.0;
    PyObject *v = NULL, *targets = NULL;
    Py_ssize_t tn = 0;
    int kind_is_basic = 0, kind_is_skill = 0, kind_is_ult = 0;

    v = g(act, s_kind);
    if (!v) return NULL;
    kind_is_basic = (v == s_basic) ? 1 : (PyUnicode_Check(v) && PyUnicode_Check(s_basic) ? PyUnicode_Compare(v, s_basic) == 0 : PyObject_RichCompareBool(v, s_basic, Py_EQ));
    if (kind_is_basic < 0) { Py_DECREF(v); return NULL; }
    kind_is_skill = (kind_is_basic) ? 0 : ((v == s_skill) ? 1 : (PyUnicode_Check(v) && PyUnicode_Check(s_skill) ? PyUnicode_Compare(v, s_skill) == 0 : PyObject_RichCompareBool(v, s_skill, Py_EQ)));
    if (kind_is_skill < 0) { Py_DECREF(v); return NULL; }
    kind_is_ult = (kind_is_basic || kind_is_skill) ? 0 : ((v == s_ult) ? 1 : (PyUnicode_Check(v) && PyUnicode_Check(s_ult) ? PyUnicode_Compare(v, s_ult) == 0 : PyObject_RichCompareBool(v, s_ult, Py_EQ)));
    if (kind_is_ult < 0) { Py_DECREF(v); return NULL; }
    if (kind_is_skill) s = 2.3;
    else if (kind_is_ult) s = 3.6;
    else s = 1.0;   /* KIND_W.get(kind, 1.0)，含 basic==1.0 */

    targets = g(act, s_targets);
    if (!targets) { Py_DECREF(v); return NULL; }
    {
        PyObject *seq = PySequence_Fast(targets, "targets");
        Py_DECREF(targets);
        if (!seq) { Py_DECREF(v); return NULL; }
        targets = seq;
        tn = PySequence_Fast_GET_SIZE(seq);
    }
    if (tn > 0) {
        double mh = 0.0; int have = 0;
        for (Py_ssize_t i = 0; i < tn; i++) {
            PyObject *tid = PySequence_Fast_GET_ITEM(targets, i);
            PyObject *t = team_by_tid_impl(game, tid);
            if (!t) { Py_DECREF(targets); Py_DECREF(v); return NULL; }
            if (t != Py_None) {
                PyObject *al = g(t, k_alive);
                if (!al) { Py_DECREF(t); Py_DECREF(targets); Py_DECREF(v); return NULL; }
                int alive = PyObject_IsTrue(al);
                Py_DECREF(al);
                if (alive < 0) { Py_DECREF(t); Py_DECREF(targets); Py_DECREF(v); return NULL; }
                if (alive) {
                    PyObject *hand = g(t, k_hand);
                    if (!hand) { Py_DECREF(t); Py_DECREF(targets); Py_DECREF(v); return NULL; }
                    Py_ssize_t hl = PyList_Check(hand) ? PyList_GET_SIZE(hand) : PySequence_Size(hand);
                    Py_DECREF(hand);
                    long sh = 0;
                    if (team_shield_total_impl(t, &sh) < 0) { Py_DECREF(t); Py_DECREF(targets); Py_DECREF(v); return NULL; }
                    double h = (double)hl - (double)sh * 0.5;
                    if (!have || h < mh) { mh = h; have = 1; }
                }
            }
            Py_DECREF(t);
        }
        if (have) {
            double dv = 6.0 - mh;
            double mv = (dv > 0.0) ? dv : 0.0;
            s += (0.9 * mv) / 6.0;
            if (mh <= 2.0) s += 0.5;
        }
    }

    if (kind_is_skill) {
        PyObject *sn = g(act, s_skill_name);
        if (!sn) { Py_DECREF(targets); Py_DECREF(v); return NULL; }
        int ok = (sn == s_enhanced_skill) ? 1 : PyObject_RichCompareBool(sn, s_enhanced_skill, Py_EQ);
        Py_DECREF(sn);
        if (ok < 0) { Py_DECREF(targets); Py_DECREF(v); return NULL; }
        if (ok) s += 0.4;
    }
    if (kind_is_basic) {
        PyObject *spv = g(team, k_sp);
        if (!spv) { Py_DECREF(targets); Py_DECREF(v); return NULL; }
        int le0 = PyObject_RichCompareBool(spv, m_zero, Py_LE);
        Py_DECREF(spv);
        if (le0 < 0) { Py_DECREF(targets); Py_DECREF(v); return NULL; }
        if (le0) s += 0.35;
    }
    {
        PyObject *hand = g(team, k_hand);
        PyObject *hl = g(team, k_hand_limit);
        if (!hand || !hl) { Py_XDECREF(hand); Py_XDECREF(hl); Py_DECREF(targets); Py_DECREF(v); return NULL; }
        Py_ssize_t hlen = PyList_Check(hand) ? PyList_GET_SIZE(hand) : PySequence_Size(hand);
        Py_DECREF(hand);
        PyObject *hn = PyLong_FromSsize_t(hlen);
        if (!hn) { Py_DECREF(hl); Py_DECREF(targets); Py_DECREF(v); return NULL; }
        int ge = PyObject_RichCompareBool(hn, hl, Py_GE);
        Py_DECREF(hn); Py_DECREF(hl);
        if (ge < 0) { Py_DECREF(targets); Py_DECREF(v); return NULL; }
        if (ge && !kind_is_basic) s -= 0.25;
    }
    {
        PyObject *ueo = g(act, s_use_energy);
        long ue = 0;
        if (!ueo) PyErr_Clear();
        else {
            int t = PyObject_IsTrue(ueo);
            if (t < 0) { Py_DECREF(ueo); Py_DECREF(targets); Py_DECREF(v); return NULL; }
            if (t) {
                PyObject *lv = PyNumber_Long(ueo);
                if (!lv) { Py_DECREF(ueo); Py_DECREF(targets); Py_DECREF(v); return NULL; }
                ue = PyLong_AsLong(lv);
                Py_DECREF(lv);
                if (ue == -1 && PyErr_Occurred()) { Py_DECREF(ueo); Py_DECREF(targets); Py_DECREF(v); return NULL; }
            }
            Py_DECREF(ueo);
        }
        if (ue) {
            long low_tgt = 99;
            for (Py_ssize_t i = 0; i < tn; i++) {
                PyObject *tid = PySequence_Fast_GET_ITEM(targets, i);
                PyObject *t = team_by_tid_impl(game, tid);
                if (!t) { Py_DECREF(targets); Py_DECREF(v); return NULL; }
                if (t != Py_None) {
                    PyObject *al = g(t, k_alive);
                    if (!al) { Py_DECREF(t); Py_DECREF(targets); Py_DECREF(v); return NULL; }
                    int alive = PyObject_IsTrue(al);
                    Py_DECREF(al);
                    if (alive < 0) { Py_DECREF(t); Py_DECREF(targets); Py_DECREF(v); return NULL; }
                    if (alive) {
                        PyObject *hand = g(t, k_hand);
                        if (!hand) { Py_DECREF(t); Py_DECREF(targets); Py_DECREF(v); return NULL; }
                        long hl = PyList_Check(hand) ? (long)PyList_GET_SIZE(hand) : (long)PySequence_Size(hand);
                        Py_DECREF(hand);
                        if (hl < low_tgt) low_tgt = hl;
                    }
                }
                Py_DECREF(t);
            }
            if (low_tgt <= 3) s += 0.12 * (double)ue;
            else s -= 0.05 * (double)ue;
        }
    }
    Py_DECREF(targets);
    Py_DECREF(v);
    return PyFloat_FromDouble(s);
}

static PyObject *fc_static_score(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *act;
    if (!PyArg_ParseTuple(args, "OOO", &game, &team, &act)) return NULL;
    return static_score_impl(game, team, act);
}


/* =====================================================================
 * 第六部分：ai/env.py enumerate_actions 的 C 版
 * ===================================================================== */
static PyObject *g_action_type = NULL;
static PyObject *s_empty_str = NULL;
static PyObject *s_lit_qn, *s_lit_pg, *s_lit_sp, *s_lit_arrow, *s_lit_argseq, *s_lit_jg, *s_lit_ult;
static PyObject *s_season_mechanic, *s_du_ming, *s_target_self, *s_needs, *s_card_uid, *s_args,
    *s_label, *s_recast, *s_game_over, *s_action_type_nm;

static PyObject *fc_set_action_type(PyObject *self, PyObject *args)
{
    PyObject *t;
    if (!PyArg_ParseTuple(args, "O", &t)) return NULL;
    Py_XDECREF(g_action_type);
    g_action_type = t;
    Py_INCREF(t);
    Py_RETURN_NONE;
}


/* 按 Python f-string 的方式拼标签：lit0 + str(obj0) + lit1 + ... + litN（lits 为 str 对象） */
static PyObject *
build_label(PyObject *const *lits, PyObject *const *objs, int nobj)
{
    PyObject *pieces = PyList_New(nobj * 2 + 1);
    if (!pieces) return NULL;
    Py_INCREF(lits[0]);
    PyList_SET_ITEM(pieces, 0, lits[0]);
    for (int i = 0; i < nobj; i++) {
        PyObject *sv = PyObject_Str(objs[i]);
        if (!sv) { Py_DECREF(pieces); return NULL; }
        PyList_SET_ITEM(pieces, 2 * i + 1, sv);
        Py_INCREF(lits[i + 1]);
        PyList_SET_ITEM(pieces, 2 * i + 2, lits[i + 1]);
    }
    PyObject *res = PyUnicode_Join(s_empty_str, pieces);
    Py_DECREF(pieces);
    return res;
}

static PyObject *
build_label_opt(int with_labels, PyObject *const *lits, PyObject *const *objs, int nobj)
{
    if (!with_labels) { Py_INCREF(s_empty_str); return s_empty_str; }
    return build_label(lits, objs, nobj);
}

static PyObject *
mk_action(PyObject *kind, PyObject *uid, PyObject *skill_name, PyObject *targets,
          PyObject *args, PyObject *label, PyObject *use_energy)
{
    if (!g_action_type || !s_kind || !s_card_uid || !s_skill_name || !s_targets || !s_args || !s_label || !s_use_energy) {
        PyErr_SetString(PyExc_RuntimeError, "mk_action: null global");
        return NULL;
    }
    PyObject *inst = new_inst(g_action_type);
    if (!inst) return NULL;
    PyObject *d = inst_dict(inst);
    if (!d) { Py_DECREF(inst); return NULL; }
    if (!PyDict_Check(d)) { PyErr_SetString(PyExc_RuntimeError, "mk_action: d not dict"); Py_DECREF(d); Py_DECREF(inst); return NULL; }
    int bad = 0;
    bad |= PyDict_SetItem(d, s_kind, kind);
    bad |= PyDict_SetItem(d, s_card_uid, uid);
    bad |= PyDict_SetItem(d, s_skill_name, skill_name);
    bad |= PyDict_SetItem(d, s_targets, targets);
    bad |= PyDict_SetItem(d, s_args, args);
    bad |= PyDict_SetItem(d, s_label, label);
    bad |= PyDict_SetItem(d, s_use_energy, use_energy);
    Py_DECREF(d);
    if (bad) { Py_DECREF(inst); return NULL; }
    return inst;
}

static int
emit_with_energy(PyObject *out, PyObject *kind, PyObject *uid, PyObject *skill_name,
                 PyObject *targets, PyObject *args, PyObject *base_label, PyObject *eopts,
                 int with_labels)
{
    Py_ssize_t en = PyList_GET_SIZE(eopts);
    if (en == 1 && PyList_GET_ITEM(eopts, 0) == m_zero) {
        PyObject *act = mk_action(kind, uid, skill_name, targets, args, base_label, m_zero);
        if (!act) return -1;
        int rc = PyList_Append(out, act);
        Py_DECREF(act);
        return rc < 0 ? -1 : 0;
    }
    for (Py_ssize_t i = 0; i < en; i++) {
        PyObject *u = PyList_GET_ITEM(eopts, i);
        int is0 = (u == m_zero) ? 1 : PyObject_RichCompareBool(u, m_zero, Py_EQ);
        if (is0 < 0) return -1;
        PyObject *label;
        if (is0 || !with_labels) {
            label = Py_NewRef(base_label);
        } else {
            PyObject *objs2[2] = {base_label, u};
            PyObject *lits_suf[3] = {s_empty_str, s_lit_qn, s_empty_str};
            label = build_label(lits_suf, objs2, 2);
            if (!label) return -1;
        }
        PyObject *act = mk_action(kind, uid, skill_name, targets, args, label, u);
        Py_DECREF(label);
        if (!act) return -1;
        int rc = PyList_Append(out, act);
        Py_DECREF(act);
        if (rc < 0) return -1;
    }
    return 0;
}

/* target_combos(game, team, needs, include_self)（直接调 C 内部实现） */
static PyObject *
target_combos_call(PyObject *game, PyObject *team, PyObject *needs_obj, int include_self)
{
    long needs = PyLong_AsLong(needs_obj);
    if (needs == -1 && PyErr_Occurred()) return NULL;
    return target_combos_impl(game, team, needs, include_self);
}

static PyObject *
action_args_variants_call(PyObject *game, PyObject *team, PyObject *card, PyObject *sd, PyObject *tgts)
{
    PyObject *args = PyTuple_Pack(5, game, team, card, sd, tgts);
    if (!args) return NULL;
    PyObject *r = fc_action_args_variants(NULL, args);
    Py_DECREF(args);
    return r;
}

static PyObject *
make_targets_impl(PyObject *game, PyObject *combo)
{
    PyObject *seq = PySequence_Fast(combo, "targets");
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject *lst = PyList_New(n);
    if (!lst) { Py_DECREF(seq); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *tid = PySequence_Fast_GET_ITEM(seq, i);
        PyObject *t = team_by_tid_impl(game, tid);
        if (!t) { Py_DECREF(lst); Py_DECREF(seq); return NULL; }
        PyList_SET_ITEM(lst, i, t);
    }
    Py_DECREF(seq);
    return lst;
}

/* int(sd.get("needs", 1 if sd.get("kind") == "skill" else 0)) */
static int
sd_needs_impl(PyObject *sd, long *out)
{
    PyObject *kv = PyDict_GetItemWithError(sd, s_kind);
    if (!kv && PyErr_Occurred()) return -1;
    int is_skill = 0;
    if (kv) {
        is_skill = (kv == s_skill) ? 1 : PyObject_RichCompareBool(kv, s_skill, Py_EQ);
        if (is_skill < 0) return -1;
    }
    PyObject *nv = PyDict_GetItemWithError(sd, s_needs);
    if (!nv && PyErr_Occurred()) return -1;
    if (!nv) { *out = is_skill ? 1 : 0; return 0; }
    PyObject *lv = PyNumber_Long(nv);
    if (!lv) return -1;
    long v = PyLong_AsLong(lv);
    Py_DECREF(lv);
    if (v == -1 && PyErr_Occurred()) return -1;
    *out = v;
    return 0;
}

/* sd.get("target_self") 的真值（缺失为 0） */
static int
sd_target_self_impl(PyObject *sd, int *out)
{
    PyObject *ts = PyDict_GetItemWithError(sd, s_target_self);
    if (!ts && PyErr_Occurred()) return -1;
    if (!ts) { *out = 0; return 0; }
    int t = PyObject_IsTrue(ts);
    if (t < 0) return -1;
    *out = t;
    return 0;
}

static PyObject *
enumerate_actions_impl(PyObject *game, PyObject *team, int include_enhanced, int with_labels)
{
    PyObject *out = NULL, *hand_snap = NULL, *eopts = NULL;
    PyObject *uid = NULL, *cname = NULL, *bsd = NULL, *combos = NULL, *sopts = NULL;
    PyObject *tgts = NULL, *alist = NULL, *lbl = NULL, *namev = NULL;
    int ret_null = 0;

    /* if not team.alive or game.game_over: return [] */
    {
        PyObject *al = g(team, k_alive);
        if (!al) return NULL;
        int alive = PyObject_IsTrue(al);
        Py_DECREF(al);
        if (alive < 0) return NULL;
        if (!alive) return PyList_New(0);
    }
    {
        PyObject *go = g(game, s_game_over);
        if (!go) return NULL;
        int over = PyObject_IsTrue(go);
        Py_DECREF(go);
        if (over < 0) return NULL;
        if (over) return PyList_New(0);
    }
    out = PyList_New(0);
    if (!out) return NULL;

    /* eopts */
    {
        PyObject *sm = g(game, s_season_mechanic);
        if (!sm) { PyErr_Clear(); }
        int gamble = 0;
        if (sm && sm != Py_None) {
            gamble = (sm == s_du_ming) ? 1 : PyObject_RichCompareBool(sm, s_du_ming, Py_EQ);
            if (gamble < 0) { Py_DECREF(sm); goto done; }
        }
        Py_XDECREF(sm);
        if (gamble) {
            PyObject *a1 = PyTuple_Pack(1, team);
            if (!a1) goto done;
            eopts = fc_energy_options(NULL, a1);
            Py_DECREF(a1);
            if (!eopts) goto done;
        } else {
            eopts = PyList_New(1);
            if (!eopts) goto done;
            PyList_SET_ITEM(eopts, 0, PyLong_FromLong(0));
        }
    }
    {
        PyObject *hand = g(team, k_hand);
        if (!hand) goto done;
        hand_snap = PySequence_List(hand);
        Py_DECREF(hand);
        if (!hand_snap) goto done;
    }

    Py_ssize_t hn = PyList_GET_SIZE(hand_snap);
    for (Py_ssize_t hi = 0; hi < hn; hi++) {
        PyObject *card = PyList_GET_ITEM(hand_snap, hi);
        {
            PyObject *cur_hand = g(team, k_hand);
            if (!cur_hand) goto done;
            int has = list_contains_impl(cur_hand, card);
            Py_DECREF(cur_hand);
            if (has < 0) goto done;
            if (!has) continue;
        }
        Py_CLEAR(uid); Py_CLEAR(cname);
        uid = g(card, k_uid);
        if (!uid) goto done;
        cname = g(card, k_name);
        if (!cname) goto done;
        Py_CLEAR(bsd);

        /* ---------- 普攻 ---------- */
        bsd = basic_option_impl(game, team, card);
        if (!bsd) goto done;
        if (bsd != Py_None) {
            long needs;
            {
                PyObject *nv = PyDict_GetItemWithError(bsd, s_needs);
                if (!nv && PyErr_Occurred()) goto done;
                if (nv) {
                    PyObject *lv = PyNumber_Long(nv);
                    if (!lv) goto done;
                    needs = PyLong_AsLong(lv);
                    Py_DECREF(lv);
                    if (needs == -1 && PyErr_Occurred()) goto done;
                } else needs = 1;
            }
            PyObject *needs_obj = PyLong_FromLong(needs);
            if (!needs_obj) goto done;
            Py_CLEAR(combos);
            combos = target_combos_call(game, team, needs_obj, 0);
            Py_DECREF(needs_obj);
            if (!combos) goto done;
            for (Py_ssize_t ci = 0; ci < PyList_GET_SIZE(combos); ci++) {
                PyObject *combo = PyList_GET_ITEM(combos, ci);
                Py_CLEAR(lbl);
                {
                    PyObject *objs2[2] = {cname, combo};
                    PyObject *lits_basic[3] = {s_empty_str, s_lit_pg, s_empty_str};
                    lbl = build_label_opt(with_labels, lits_basic, objs2, 2);
                }
                if (!lbl) goto done;
                if (emit_with_energy(out, s_basic, uid, s_empty_str, combo, empty_tuple, lbl, eopts, with_labels) < 0) goto done;
            }
            Py_CLEAR(combos);
        }
        Py_CLEAR(bsd);

        /* ---------- 战绩 ---------- */
        sopts = skill_options_impl(game, team, card, 0);
        if (!sopts) goto done;
        for (Py_ssize_t si = 0; si < PyList_GET_SIZE(sopts); si++) {
            PyObject *tup = PyList_GET_ITEM(sopts, si);
            PyObject *sname = PyTuple_GET_ITEM(tup, 0);
            PyObject *sd = PyTuple_GET_ITEM(tup, 1);
            if (!include_enhanced) {
                PyObject *kv = PyDict_GetItemWithError(sd, s_kind);
                if (!kv && PyErr_Occurred()) goto done;
                if (kv) {
                    int eq = (kv == s_enhanced_skill) ? 1 : PyObject_RichCompareBool(kv, s_enhanced_skill, Py_EQ);
                    if (eq < 0) goto done;
                    if (eq) continue;
                }
            }
            long needs;
            if (sd_needs_impl(sd, &needs) < 0) goto done;
            int self_flag = 0;
            if (sd_target_self_impl(sd, &self_flag) < 0) goto done;
            PyObject *needs_obj = PyLong_FromLong(needs);
            if (!needs_obj) goto done;
            Py_CLEAR(combos);
            combos = target_combos_call(game, team, needs_obj, self_flag);
            Py_DECREF(needs_obj);
            if (!combos) goto done;
            if (needs > 0 && PyList_GET_SIZE(combos) == 0) { Py_CLEAR(combos); continue; }
            if (needs <= 0) {
                Py_CLEAR(combos);
                combos = PyList_New(1);
                if (!combos) goto done;
                Py_INCREF(empty_tuple);
                PyList_SET_ITEM(combos, 0, empty_tuple);
            }
            Py_CLEAR(namev);
            {
                PyObject *nm = PyDict_GetItemWithError(sd, k_name);
                if (!nm && PyErr_Occurred()) { Py_CLEAR(combos); goto done; }
                namev = Py_NewRef(nm ? nm : sname);
            }
            for (Py_ssize_t ci = 0; ci < PyList_GET_SIZE(combos); ci++) {
                PyObject *combo = PyList_GET_ITEM(combos, ci);
                Py_CLEAR(tgts);
                tgts = make_targets_impl(game, combo);
                if (!tgts) { Py_CLEAR(combos); goto done; }
                Py_CLEAR(alist);
                alist = action_args_variants_call(game, team, card, sd, tgts);
                if (!alist) { Py_CLEAR(combos); goto done; }
                for (Py_ssize_t ai = 0; ai < PyList_GET_SIZE(alist); ai++) {
                    PyObject *aargs = PyList_GET_ITEM(alist, ai);
                    Py_CLEAR(lbl);
                    {
                        PyObject *objs2[4] = {cname, namev, combo, aargs};
                        PyObject *lits_skl[5] = {s_empty_str, s_lit_sp, s_lit_arrow, s_lit_argseq, s_empty_str};
                        lbl = build_label_opt(with_labels, lits_skl, objs2, 4);
                    }
                    if (!lbl) { Py_CLEAR(combos); goto done; }
                    if (emit_with_energy(out, s_skill, uid, sname, combo, aargs, lbl, eopts, with_labels) < 0) { Py_CLEAR(combos); goto done; }
                }
            }
            Py_CLEAR(combos);
        }
        Py_CLEAR(sopts);

        /* ---------- 刻律德菈重放 ---------- */
        {
            long jv = 0;
            if (team_eff_sum(team, s_JUNGONG, &jv) < 0) goto done;
            int do_recast = 0;
            if (jv >= 6) {
                PyObject *su = g(card, k_skill_used);
                if (!su) goto done;
                do_recast = PyObject_RichCompareBool(su, m_zero, Py_GT);
                Py_DECREF(su);
                if (do_recast < 0) goto done;
            }
            if (do_recast) {
                sopts = skill_options_impl(game, team, card, 1);
                if (!sopts) goto done;
                for (Py_ssize_t si = 0; si < PyList_GET_SIZE(sopts); si++) {
                    PyObject *tup = PyList_GET_ITEM(sopts, si);
                    PyObject *sname = PyTuple_GET_ITEM(tup, 0);
                    PyObject *sd = PyTuple_GET_ITEM(tup, 1);
                    long needs;
                    if (sd_needs_impl(sd, &needs) < 0) goto done;
                    int self_flag = 0;
                    if (sd_target_self_impl(sd, &self_flag) < 0) goto done;
                    PyObject *needs_obj = PyLong_FromLong(needs);
                    if (!needs_obj) goto done;
                    Py_CLEAR(combos);
                    combos = target_combos_call(game, team, needs_obj, self_flag);
                    Py_DECREF(needs_obj);
                    if (!combos) goto done;
                    if (needs > 0 && PyList_GET_SIZE(combos) == 0) { Py_CLEAR(combos); continue; }
                    if (needs <= 0) {
                        Py_CLEAR(combos);
                        combos = PyList_New(1);
                        if (!combos) goto done;
                        Py_INCREF(empty_tuple);
                        PyList_SET_ITEM(combos, 0, empty_tuple);
                    }
                    Py_CLEAR(namev);
                    {
                        PyObject *nm = PyDict_GetItemWithError(sd, k_name);
                        if (!nm && PyErr_Occurred()) { Py_CLEAR(combos); goto done; }
                        namev = Py_NewRef(nm ? nm : sname);
                    }
                    for (Py_ssize_t ci = 0; ci < PyList_GET_SIZE(combos); ci++) {
                        PyObject *combo = PyList_GET_ITEM(combos, ci);
                        Py_CLEAR(tgts);
                        tgts = make_targets_impl(game, combo);
                        if (!tgts) { Py_CLEAR(combos); goto done; }
                        Py_CLEAR(alist);
                        alist = action_args_variants_call(game, team, card, sd, tgts);
                        if (!alist) { Py_CLEAR(combos); goto done; }
                        for (Py_ssize_t ai = 0; ai < PyList_GET_SIZE(alist); ai++) {
                            PyObject *aargs = PyList_GET_ITEM(alist, ai);
                            Py_CLEAR(lbl);
                            {
                                PyObject *objs2[3] = {cname, namev, combo};
                                PyObject *lits_rec[4] = {s_lit_jg, s_lit_sp, s_lit_arrow, s_empty_str};
                                lbl = build_label_opt(with_labels, lits_rec, objs2, 3);
                            }
                            if (!lbl) { Py_CLEAR(combos); goto done; }
                            if (emit_with_energy(out, s_recast, uid, sname, combo, aargs, lbl, eopts, with_labels) < 0) { Py_CLEAR(combos); goto done; }
                        }
                    }
                    Py_CLEAR(combos);
                }
                Py_CLEAR(sopts);
            }
        }

        /* ---------- 终结技 ---------- */
        {
            int ur = 0;
            if (ult_ready_impl(game, team, card, &ur) < 0) goto done;
            if (ur) {
                PyObject *kit = kit_of(game, card);
                if (!kit) goto done;
                PyObject *skills = NULL;
                if (kit != Py_None) {
                    skills = PyDict_GetItemWithError(kit, s_skills);
                    if (!skills && PyErr_Occurred()) { Py_DECREF(kit); goto done; }
                }
                PyObject *sd_ult = NULL;
                if (skills && PyDict_Check(skills)) {
                    sd_ult = PyDict_GetItemWithError(skills, s_ult);
                    if (!sd_ult && PyErr_Occurred()) { Py_DECREF(kit); goto done; }
                }
                int has_sd = 0;
                if (sd_ult) {
                    has_sd = PyObject_IsTrue(sd_ult);
                    if (has_sd < 0) { Py_DECREF(kit); goto done; }
                }
                if (has_sd) {
                    long needs;
                    {
                        PyObject *nv = PyDict_GetItemWithError(sd_ult, s_needs);
                        if (!nv && PyErr_Occurred()) { Py_DECREF(kit); goto done; }
                        if (nv) {
                            PyObject *lv = PyNumber_Long(nv);
                            if (!lv) { Py_DECREF(kit); goto done; }
                            needs = PyLong_AsLong(lv);
                            Py_DECREF(lv);
                            if (needs == -1 && PyErr_Occurred()) { Py_DECREF(kit); goto done; }
                        } else needs = 0;
                    }
                    PyObject *needs_obj = PyLong_FromLong(needs);
                    if (!needs_obj) { Py_DECREF(kit); goto done; }
                    Py_CLEAR(combos);
                    combos = target_combos_call(game, team, needs_obj, 0);
                    Py_DECREF(needs_obj);
                    if (!combos) { Py_DECREF(kit); goto done; }
                    if (needs > 0 && PyList_GET_SIZE(combos) == 0) { Py_CLEAR(combos); Py_DECREF(kit); continue; }
                    if (needs <= 0) {
                        Py_CLEAR(combos);
                        combos = PyList_New(1);
                        if (!combos) { Py_DECREF(kit); goto done; }
                        Py_INCREF(empty_tuple);
                        PyList_SET_ITEM(combos, 0, empty_tuple);
                    }
                    for (Py_ssize_t ci = 0; ci < PyList_GET_SIZE(combos); ci++) {
                        PyObject *combo = PyList_GET_ITEM(combos, ci);
                        Py_CLEAR(tgts);
                        tgts = make_targets_impl(game, combo);
                        if (!tgts) { Py_CLEAR(combos); Py_DECREF(kit); goto done; }
                        Py_CLEAR(alist);
                        alist = action_args_variants_call(game, team, card, sd_ult, tgts);
                        if (!alist) { Py_CLEAR(combos); Py_DECREF(kit); goto done; }
                        for (Py_ssize_t ai = 0; ai < PyList_GET_SIZE(alist); ai++) {
                            PyObject *aargs = PyList_GET_ITEM(alist, ai);
                            Py_CLEAR(lbl);
                            {
                                PyObject *objs2[3] = {cname, combo, aargs};
                                PyObject *lits_ult[4] = {s_empty_str, s_lit_ult, s_lit_argseq, s_empty_str};
                                lbl = build_label_opt(with_labels, lits_ult, objs2, 3);
                            }
                            if (!lbl) { Py_CLEAR(combos); Py_DECREF(kit); goto done; }
                            if (emit_with_energy(out, s_ult, uid, s_empty_str, combo, aargs, lbl, eopts, with_labels) < 0) { Py_CLEAR(combos); Py_DECREF(kit); goto done; }
                        }
                    }
                    Py_CLEAR(combos);
                }
                Py_DECREF(kit);
            }
        }
    }
    ret_null = 0;
done:
    Py_XDECREF(hand_snap); Py_XDECREF(eopts); Py_XDECREF(uid); Py_XDECREF(cname);
    Py_XDECREF(bsd); Py_XDECREF(combos); Py_XDECREF(sopts); Py_XDECREF(tgts);
    Py_XDECREF(alist); Py_XDECREF(lbl); Py_XDECREF(namev);
    if (ret_null || PyErr_Occurred()) { Py_XDECREF(out); return NULL; }
    return out;
}

static PyObject *fc_enumerate_actions(PyObject *self, PyObject *args)
{
    PyObject *game, *team; int inc = 1, with_labels = 1;
    if (!PyArg_ParseTuple(args, "OO|pp", &game, &team, &inc, &with_labels)) return NULL;
    return enumerate_actions_impl(game, team, inc, with_labels);
}


/* =====================================================================
 * 第七部分：trigger_passives / _trigger_other_turn_start 的 C 版
 * ===================================================================== */
static PyObject *s_passives, *s_trigger, *s_impl_k, *s_passive_kind, *s_other_turn_start, *s_av_clock, *f_eps;

static PyObject *s_pcache;

static PyObject *
passive_entry_for(PyObject *game, PyObject *card)
{
    PyObject *assets = g(game, s_assets_k);
    if (!assets) return NULL;
    PyObject *cache = g(assets, s_pcache);
    if (!cache) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) { Py_DECREF(assets); return NULL; }
        PyErr_Clear();
        cache = PyDict_New();
        if (!cache) { Py_DECREF(assets); return NULL; }
        if (PyObject_SetAttr(assets, s_pcache, cache) < 0) { Py_DECREF(cache); Py_DECREF(assets); return NULL; }
    }
    Py_DECREF(assets);
    PyObject *key = g(card, k_key);
    if (!key) { Py_DECREF(cache); return NULL; }
    PyObject *ent = PyDict_GetItemWithError(cache, key);
    if (ent) {
        Py_INCREF(ent);
        Py_DECREF(key); Py_DECREF(cache);
        return ent;
    }
    if (PyErr_Occurred()) { Py_DECREF(key); Py_DECREF(cache); return NULL; }
    PyObject *kit = kit_of(game, card);
    if (!kit) { Py_DECREF(key); Py_DECREF(cache); return NULL; }
    PyObject *d = PyDict_New();
    if (!d) { Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
    if (kit != Py_None && PyDict_Check(kit)) {
        PyObject *passives = PyDict_GetItemWithError(kit, s_passives);
        if (!passives && PyErr_Occurred()) { Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
        if (passives) {
            PyObject *seq = PySequence_Fast(passives, "passives");
            if (!seq) { Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
            Py_ssize_t pn = PySequence_Fast_GET_SIZE(seq);
            for (Py_ssize_t j = 0; j < pn; j++) {
                PyObject *p = PySequence_Fast_GET_ITEM(seq, j);
                if (!PyDict_Check(p)) {
                    PyErr_SetString(PyExc_AttributeError, "p.get");
                    Py_DECREF(seq); Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache);
                    return NULL;
                }
                PyObject *tr = PyDict_GetItemWithError(p, s_trigger);
                if (!tr && PyErr_Occurred()) { Py_DECREF(seq); Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
                PyObject *im = PyDict_GetItemWithError(p, s_impl_k);
                if (!im && PyErr_Occurred()) { Py_DECREF(seq); Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
                if (!tr || !im) continue;
                int t = PyObject_IsTrue(im);
                if (t < 0) { Py_DECREF(seq); Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
                if (!t) continue;
                PyObject *lst = PyDict_GetItemWithError(d, tr);
                if (!lst) {
                    if (PyErr_Occurred()) { Py_DECREF(seq); Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
                    lst = PyList_New(0);
                    if (!lst) { Py_DECREF(seq); Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
                    if (PyDict_SetItem(d, tr, lst) < 0 || PyList_Append(lst, im) < 0) {
                        Py_DECREF(lst); Py_DECREF(seq); Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache);
                        return NULL;
                    }
                    Py_DECREF(lst);
                } else {
                    if (PyList_Append(lst, im) < 0) { Py_DECREF(seq); Py_DECREF(d); Py_DECREF(kit); Py_DECREF(key); Py_DECREF(cache); return NULL; }
                }
            }
            Py_DECREF(seq);
        }
    }
    Py_DECREF(kit);
    if (PyDict_SetItem(cache, key, d) < 0) { Py_DECREF(d); Py_DECREF(key); Py_DECREF(cache); return NULL; }
    Py_DECREF(key); Py_DECREF(cache);
    return d;
}

static int
scan_team_passives_impl(PyObject *game, PyObject *team, PyObject *trigger, PyObject *args_list, PyObject *inputs_extra, PyObject *bound)
{
    PyObject *hand = g(team, k_hand);
    if (!hand) return -1;
    PyObject *hand_snap = PySequence_List(hand);
    Py_DECREF(hand);
    if (!hand_snap) return -1;
    /* 把 assets._fc_passives_map 取一次，循环内直接查表（miss 才走 passive_entry_for） */
    PyObject *cache = NULL;
    {
        PyObject *assets = g(game, s_assets_k);
        if (!assets) { Py_DECREF(hand_snap); return -1; }
        cache = g(assets, s_pcache);
        if (!cache) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) { Py_DECREF(assets); Py_DECREF(hand_snap); return -1; }
            PyErr_Clear();
            cache = PyDict_New();
            if (!cache) { Py_DECREF(assets); Py_DECREF(hand_snap); return -1; }
            if (PyObject_SetAttr(assets, s_pcache, cache) < 0) { Py_DECREF(cache); Py_DECREF(assets); Py_DECREF(hand_snap); return -1; }
        }
        Py_DECREF(assets);
        if (!PyDict_Check(cache)) { Py_DECREF(cache); Py_DECREF(hand_snap); PyErr_SetString(PyExc_TypeError, "passive cache not dict"); return -1; }
    }
    PyObject *call_args = NULL, *empty_lst = NULL;
    int rc = 0;
    Py_ssize_t hn = PyList_GET_SIZE(hand_snap);
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PyList_GET_ITEM(hand_snap, i);
        PyObject *cur_hand = g(team, k_hand);
        if (!cur_hand) { rc = -1; goto done; }
        int has = list_contains_impl(cur_hand, c);
        Py_DECREF(cur_hand);
        if (has < 0) { rc = -1; goto done; }
        if (!has) continue;
        PyObject *ent = NULL;
        PyObject *ckey = g(c, k_key);
        if (!ckey) { rc = -1; goto done; }
        ent = PyDict_GetItemWithError(cache, ckey);
        Py_DECREF(ckey);
        if (ent) {
            Py_INCREF(ent);
        } else {
            if (PyErr_Occurred()) { rc = -1; goto done; }
            ent = passive_entry_for(game, c);
            if (!ent) { rc = -1; goto done; }
        }
        PyObject *impls = PyDict_GetItemWithError(ent, trigger);
        if (!impls && PyErr_Occurred()) { Py_DECREF(ent); rc = -1; goto done; }
        if (impls) {
            Py_ssize_t pn = PyList_GET_SIZE(impls);
            for (Py_ssize_t j = 0; j < pn; j++) {
                PyObject *im = PyList_GET_ITEM(impls, j);
                if (!empty_lst) { empty_lst = PyList_New(0); if (!empty_lst) { Py_DECREF(ent); rc = -1; goto done; } }
                Py_CLEAR(call_args);
                call_args = PyTuple_Pack(10, team, c, im, empty_lst, args_list, s_passive_kind,
                                         Py_None, m_zero, inputs_extra, m_zero);
                if (!call_args) { Py_DECREF(ent); rc = -1; goto done; }
                PyObject *r = PyObject_CallObject(bound, call_args);
                if (!r) { Py_DECREF(ent); rc = -1; goto done; }
                Py_DECREF(r);
            }
        }
        Py_DECREF(ent);
    }
done:
    Py_XDECREF(cache);
    Py_XDECREF(hand_snap); Py_XDECREF(call_args); Py_XDECREF(empty_lst);
    return rc;
}

/* trigger_passives(self, team, trigger, args=None, inputs_extra=None) */
static PyObject *fc_trigger_passives(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *trigger, *targs = Py_None, *inputs_extra = Py_None;
    if (!PyArg_ParseTuple(args, "OOO|OO", &game, &team, &trigger, &targs, &inputs_extra)) return NULL;
    PyObject *bound = PyObject_GetAttrString(game, "run_impl");
    if (!bound) return NULL;
    PyObject *args_list;
    if (targs == Py_None) {
        args_list = PyList_New(0);
    } else {
        int t = PyObject_IsTrue(targs);
        if (t < 0) { Py_DECREF(bound); return NULL; }
        if (t) args_list = Py_NewRef(targs);
        else args_list = PyList_New(0);
    }
    if (!args_list) { Py_DECREF(bound); return NULL; }
    int rc = scan_team_passives_impl(game, team, trigger, args_list, inputs_extra, bound);
    Py_DECREF(args_list); Py_DECREF(bound);
    if (rc < 0) return NULL;
    Py_RETURN_NONE;
}

/* _trigger_other_turn_start(self, cur_team) */
static PyObject *fc_trigger_other_turn_start(PyObject *self, PyObject *args)
{
    PyObject *game, *cur_team;
    if (!PyArg_ParseTuple(args, "OO", &game, &cur_team)) return NULL;
    PyObject *bound = NULL, *rnd = NULL, *args_list = NULL, *teams_snap = NULL;
    /* rnd = int(self.av_clock // 100 + 1e-9) */
    PyObject *clock = g(game, s_av_clock);
    if (!clock) return NULL;
    {
        PyObject *hundred = PyLong_FromLong(100);
        if (!hundred) { Py_DECREF(clock); return NULL; }
        PyObject *fd = PyNumber_FloorDivide(clock, hundred);
        Py_DECREF(hundred);
        Py_DECREF(clock);
        if (!fd) return NULL;
        PyObject *sum = PyNumber_Add(fd, f_eps);
        Py_DECREF(fd);
        if (!sum) return NULL;
        rnd = PyNumber_Long(sum);
        Py_DECREF(sum);
        if (!rnd) return NULL;
    }
    args_list = PyList_New(1);
    if (!args_list) { Py_DECREF(rnd); return NULL; }
    PyList_SET_ITEM(args_list, 0, rnd);
    bound = PyObject_GetAttrString(game, "run_impl");
    if (!bound) { Py_DECREF(args_list); return NULL; }
    {
        PyObject *teams = g(game, k_teams);
        if (!teams) goto fail;
        teams_snap = PySequence_List(teams);
        Py_DECREF(teams);
        if (!teams_snap) goto fail;
    }
    {
        Py_ssize_t tn = PyList_GET_SIZE(teams_snap);
        int rc = 0;
        for (Py_ssize_t i = 0; i < tn; i++) {
            PyObject *t = PyList_GET_ITEM(teams_snap, i);
            if (t == cur_team) continue;
            PyObject *al = g(t, k_alive);
            if (!al) { rc = -1; break; }
            int alive = PyObject_IsTrue(al);
            Py_DECREF(al);
            if (alive < 0) { rc = -1; break; }
            if (!alive) continue;
            if (scan_team_passives_impl(game, t, s_other_turn_start, args_list, Py_None, bound) < 0) { rc = -1; break; }
        }
        Py_DECREF(teams_snap); Py_DECREF(args_list); Py_DECREF(bound);
        if (rc < 0) return NULL;
        Py_RETURN_NONE;
    }
fail:
    Py_XDECREF(teams_snap); Py_DECREF(args_list); Py_DECREF(bound);
    return NULL;
}


/* =====================================================================
 * 第七部分 B：Game 方法的 fastcall 描述符版（消除 Python 包装层的调用开销）
 * ===================================================================== */
static long g_isa_self = 1, g_isa_aem = 14, g_isa_all = 15;
static PyObject *s_duel_a, *s_duel_b, *s_energy_mode_k, *s_TAUNT;

static PyObject *fc_set_isa(PyObject *self, PyObject *args)
{
    long selfv, aemv, allv;
    if (!PyArg_ParseTuple(args, "lll", &selfv, &aemv, &allv)) return NULL;
    g_isa_self = selfv; g_isa_aem = aemv; g_isa_all = allv;
    Py_RETURN_NONE;
}

static int
bind_args(PyObject *kwnames, PyObject *const *args, Py_ssize_t nargs,
          const char **names, PyObject **slots, unsigned char *filled, int nslots)
{
    if (nargs > nslots) {
        PyErr_SetString(PyExc_TypeError, "too many positional arguments");
        return -1;
    }
    for (Py_ssize_t i = 0; i < nargs; i++) {
        slots[i] = args[i];
        filled[i] = 1;
    }
    Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    for (Py_ssize_t j = 0; j < nkw; j++) {
        PyObject *nm = PyTuple_GET_ITEM(kwnames, j);
        PyObject *val = args[nargs + j];
        int idx = -1;
        if (PyUnicode_Check(nm)) {
            for (int k = 0; k < nslots; k++) {
                if (PyUnicode_CompareWithASCIIString(nm, names[k]) == 0) { idx = k; break; }
            }
        }
        if (idx < 0) {
            PyErr_SetString(PyExc_TypeError, "unexpected keyword argument");
            return -1;
        }
        if (filled[idx]) {
            PyErr_Format(PyExc_TypeError, "got multiple values for argument '%s'", names[idx]);
            return -1;
        }
        slots[idx] = val;
        filled[idx] = 1;
    }
    return 0;
}

static PyObject *
gm_energy_cap(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"card"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "energy_cap() missing card"); return NULL; }
    long cap = 100;
    if (energy_cap_impl(game, slots[0], &cap) < 0) return NULL;
    return PyLong_FromLong(cap);
}

static PyObject *
gm_energy_mode(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"card"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "energy_mode() missing card"); return NULL; }
    PyObject *kit = kit_of(game, slots[0]);
    if (!kit) return NULL;
    if (kit == Py_None || !PyDict_Check(kit)) { Py_DECREF(kit); return PyUnicode_FromString("normal"); }
    PyObject *v = PyDict_GetItemWithError(kit, s_energy_mode_k);
    PyObject *r;
    if (v) r = Py_NewRef(v);
    else if (PyErr_Occurred()) { Py_DECREF(kit); return NULL; }
    else r = PyUnicode_FromString("normal");
    Py_DECREF(kit);
    return r;
}

static PyObject *
gm_ult_ready(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[2] = {NULL, NULL}; unsigned char filled[2] = {0};
    static const char *names[2] = {"team", "card"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 2) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "ult_ready() missing args"); return NULL; }
    int r = 0;
    if (ult_ready_impl(game, slots[0], slots[1], &r) < 0) return NULL;
    return PyBool_FromLong(r);
}

static PyObject *
gm_skill_options(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[3] = {NULL, NULL, Py_False}; unsigned char filled[3] = {0};
    static const char *names[3] = {"team", "card", "recast"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 3) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "skill_options() missing args"); return NULL; }
    int recast = PyObject_IsTrue(slots[2]);
    if (recast < 0) return NULL;
    return skill_options_impl(game, slots[0], slots[1], recast);
}

static PyObject *
gm_basic_option(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[2] = {NULL, NULL}; unsigned char filled[2] = {0};
    static const char *names[2] = {"team", "card"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 2) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "basic_option() missing args"); return NULL; }
    return basic_option_impl(game, slots[0], slots[1]);
}

static PyObject *
gm_recast_options(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"team"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "recast_options() missing team"); return NULL; }
    return recast_options_impl(game, slots[0]);
}

static PyObject *
gm_trigger_passives(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[4] = {NULL, NULL, Py_None, Py_None}; unsigned char filled[4] = {0};
    static const char *names[4] = {"team", "trigger", "args", "inputs_extra"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 4) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "trigger_passives() missing args"); return NULL; }
    PyObject *t = PyTuple_Pack(5, game, slots[0], slots[1], slots[2], slots[3]);
    if (!t) return NULL;
    PyObject *r = fc_trigger_passives(NULL, t);
    Py_DECREF(t);
    return r;
}

static PyObject *
gm_trigger_other_turn_start(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"cur_team"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "_trigger_other_turn_start() missing arg"); return NULL; }
    PyObject *t = PyTuple_Pack(2, game, slots[0]);
    if (!t) return NULL;
    PyObject *r = fc_trigger_other_turn_start(NULL, t);
    Py_DECREF(t);
    return r;
}

static PyObject *
alive_enemies_impl(PyObject *game, PyObject *team)
{
    PyObject *teams = g(game, k_teams);
    if (!teams) return NULL;
    PyObject *duel = g(game, k_duel);
    if (!duel) { Py_DECREF(teams); return NULL; }
    int duel_on = 0;
    if (duel != Py_None) {
        duel_on = PyObject_IsTrue(duel);
        if (duel_on < 0) { Py_DECREF(duel); Py_DECREF(teams); return NULL; }
    }
    PyObject *tid = g(team, k_tid);
    if (!tid) { Py_DECREF(duel); Py_DECREF(teams); return NULL; }
    PyObject *da = NULL, *db = NULL;
    int in_duel = 0;
    if (duel_on) {
        if (!PyDict_Check(duel)) { PyErr_SetString(PyExc_AttributeError, "duel['a']"); Py_DECREF(tid); Py_DECREF(duel); Py_DECREF(teams); return NULL; }
        da = PyDict_GetItemWithError(duel, s_duel_a);
        if (!da && PyErr_Occurred()) { Py_DECREF(tid); Py_DECREF(duel); Py_DECREF(teams); return NULL; }
        db = PyDict_GetItemWithError(duel, s_duel_b);
        if (!db && PyErr_Occurred()) { Py_DECREF(tid); Py_DECREF(duel); Py_DECREF(teams); return NULL; }
        if (!da || !db) { PyErr_SetString(PyExc_KeyError, "duel"); Py_DECREF(tid); Py_DECREF(duel); Py_DECREF(teams); return NULL; }
        int e1 = (tid == da) ? 1 : PyObject_RichCompareBool(tid, da, Py_EQ);
        if (e1 < 0) { Py_DECREF(tid); Py_DECREF(duel); Py_DECREF(teams); return NULL; }
        if (!e1) {
            int e2 = (tid == db) ? 1 : PyObject_RichCompareBool(tid, db, Py_EQ);
            if (e2 < 0) { Py_DECREF(tid); Py_DECREF(duel); Py_DECREF(teams); return NULL; }
            in_duel = e2;
        } else in_duel = 1;
    }
    PyObject *out = PyList_New(0);
    if (!out) { Py_DECREF(tid); Py_DECREF(duel); Py_DECREF(teams); return NULL; }
    PyObject *seq = PySequence_Fast(teams, "teams");
    Py_DECREF(teams);
    if (!seq) { Py_DECREF(out); Py_DECREF(tid); Py_DECREF(duel); return NULL; }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PySequence_Fast_GET_ITEM(seq, i);
        if (t == team) continue;
        PyObject *al = g(t, k_alive);
        if (!al) goto fail;
        int alive = PyObject_IsTrue(al);
        Py_DECREF(al);
        if (alive < 0) goto fail;
        if (!alive) continue;
        if (duel_on && in_duel) {
            PyObject *tt = g(t, k_tid);
            if (!tt) goto fail;
            int e1 = (tt == da) ? 1 : PyObject_RichCompareBool(tt, da, Py_EQ);
            int e2 = 0;
            if (e1 >= 0 && !e1) e2 = (tt == db) ? 1 : PyObject_RichCompareBool(tt, db, Py_EQ);
            Py_DECREF(tt);
            if (e1 < 0 || e2 < 0) goto fail;
            if (!e1 && !e2) continue;
        }
        if (PyList_Append(out, t) < 0) goto fail;
    }
    Py_DECREF(seq); Py_DECREF(tid); Py_DECREF(duel);
    return out;
fail:
    Py_DECREF(seq); Py_DECREF(out); Py_DECREF(tid); Py_DECREF(duel);
    return NULL;
}

static PyObject *
gm_alive_enemies(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"team"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "alive_enemies() missing team"); return NULL; }
    return alive_enemies_impl(game, slots[0]);
}

static PyObject *
gm_team_by_tid(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"tid"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "team_by_tid() missing tid"); return NULL; }
    return team_by_tid_impl(game, slots[0]);
}

static PyObject *
taunt_source_impl(PyObject *game, PyObject *team)
{
    PyObject *effects = g(team, k_effects);
    if (!effects) return NULL;
    PyObject *seq = PySequence_Fast(effects, "effects");
    Py_DECREF(effects);
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PySequence_Fast_GET_ITEM(seq, i);
        PyObject *key = g(e, k_key);
        if (!key) { Py_DECREF(seq); return NULL; }
        int eq = (key == s_TAUNT) ? 1 : PyObject_RichCompareBool(key, s_TAUNT, Py_EQ);
        Py_DECREF(key);
        if (eq < 0) { Py_DECREF(seq); return NULL; }
        if (!eq) continue;
        PyObject *st = g(e, k_source_team);
        if (!st) { Py_DECREF(seq); return NULL; }
        PyObject *src = team_by_tid_impl(game, st);
        Py_DECREF(st);
        if (!src) { Py_DECREF(seq); return NULL; }
        if (src != Py_None) {
            PyObject *al = g(src, k_alive);
            if (!al) { Py_DECREF(src); Py_DECREF(seq); return NULL; }
            int alive = PyObject_IsTrue(al);
            Py_DECREF(al);
            if (alive < 0) { Py_DECREF(src); Py_DECREF(seq); return NULL; }
            if (alive) { Py_DECREF(seq); return src; }
        }
        Py_DECREF(src);
    }
    Py_DECREF(seq);
    Py_RETURN_NONE;
}

static PyObject *
gm_taunt_source(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"team"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "taunt_source() missing team"); return NULL; }
    return taunt_source_impl(game, slots[0]);
}

static PyObject *
resolve_mask_impl(PyObject *game, PyObject *team, PyObject *targets, PyObject *maskobj)
{
    long mask = PyLong_AsLong(maskobj);
    if (mask == -1 && PyErr_Occurred()) return NULL;
    if (mask == 0) return PyList_New(0);
    if (mask == g_isa_all) {
        PyObject *out = PyList_New(0);
        if (!out) return NULL;
        if (PyList_Append(out, team) < 0) { Py_DECREF(out); return NULL; }
        PyObject *en = alive_enemies_impl(game, team);
        if (!en) { Py_DECREF(out); return NULL; }
        Py_ssize_t en_n = PyList_GET_SIZE(en);
        for (Py_ssize_t i = 0; i < en_n; i++) {
            if (PyList_Append(out, PyList_GET_ITEM(en, i)) < 0) { Py_DECREF(en); Py_DECREF(out); return NULL; }
        }
        Py_DECREF(en);
        return out;
    }
    if (mask == g_isa_aem)
        return alive_enemies_impl(game, team);
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    if (mask & g_isa_self) {
        if (PyList_Append(out, team) < 0) { Py_DECREF(out); return NULL; }
    }
    Py_ssize_t tlen = PyObject_Length(targets);
    if (tlen < 0) { Py_DECREF(out); return NULL; }
    int is_list = PyList_Check(targets);
    for (int i = 0; i < 3; i++) {
        if (!(mask & (1L << (i + 1)))) continue;
        if ((Py_ssize_t)i >= tlen) continue;
        PyObject *item = NULL; int owned = 0;
        if (is_list) item = PyList_GET_ITEM(targets, i);
        else { item = PySequence_GetItem(targets, i); owned = 1; if (!item) { Py_DECREF(out); return NULL; } }
        if (item != Py_None) {
            int has = list_contains_impl(out, item);
            if (has < 0) { if (owned) Py_DECREF(item); Py_DECREF(out); return NULL; }
            if (!has) {
                if (PyList_Append(out, item) < 0) { if (owned) Py_DECREF(item); Py_DECREF(out); return NULL; }
            }
        }
        if (owned) Py_DECREF(item);
    }
    return out;
}

static PyObject *
gm_resolve_mask(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[3] = {NULL, NULL, NULL}; unsigned char filled[3] = {0};
    static const char *names[3] = {"team", "targets", "mask"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 3) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2]) { PyErr_SetString(PyExc_TypeError, "resolve_mask() missing args"); return NULL; }
    return resolve_mask_impl(game, slots[0], slots[1], slots[2]);
}


/* =====================================================================
 * 第七部分 C：Team.hand_speed / Team.speed / Team.action_value / Team.shield_total
 *              与 Card.speed 的 C 实现（速度表由 models.py 传入）
 * ===================================================================== */
static PyObject *g_type_speed_tbl = NULL, *g_path_bonus_tbl = NULL;
static PyObject *s_BURN_FULL, *s_AHHA_TIME;

static PyObject *fc_set_speed_tables(PyObject *self, PyObject *args)
{
    PyObject *ts, *pb;
    if (!PyArg_ParseTuple(args, "OO", &ts, &pb)) return NULL;
    Py_XSETREF(g_type_speed_tbl, Py_NewRef(ts));
    Py_XSETREF(g_path_bonus_tbl, Py_NewRef(pb));
    Py_RETURN_NONE;
}

static int
card_speed_long(PyObject *card, long *out)
{
    PyObject *elem = g(card, k_elem);
    if (!elem) return -1;
    PyObject *path = g(card, k_path);
    if (!path) { Py_DECREF(elem); return -1; }
    long es = 1, pb = 0;
    if (g_type_speed_tbl) {
        PyObject *v = PyDict_GetItemWithError(g_type_speed_tbl, elem);
        if (v) {
            es = PyLong_AsLong(v);
            if (es == -1 && PyErr_Occurred()) { Py_DECREF(elem); Py_DECREF(path); return -1; }
        } else if (PyErr_Occurred()) { Py_DECREF(elem); Py_DECREF(path); return -1; }
    }
    if (g_path_bonus_tbl) {
        PyObject *v = PyDict_GetItemWithError(g_path_bonus_tbl, path);
        if (v) {
            pb = PyLong_AsLong(v);
            if (pb == -1 && PyErr_Occurred()) { Py_DECREF(elem); Py_DECREF(path); return -1; }
        } else if (PyErr_Occurred()) { Py_DECREF(elem); Py_DECREF(path); return -1; }
    }
    Py_DECREF(elem); Py_DECREF(path);
    *out = es + pb;
    return 0;
}

static PyObject *
ct_speed(PyObject *card, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    long v;
    if (card_speed_long(card, &v) < 0) return NULL;
    return PyLong_FromLong(v);
}

static PyMethodDef card_methoddefs[] = {
    {"ct_speed", (PyCFunction)(void(*)(void))ct_speed, METH_FASTCALL | METH_KEYWORDS, NULL},
    {NULL, NULL, 0, NULL}};

static PyTypeObject CardMixin = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_fastclone.CardMixin",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_methods = card_methoddefs,
};

static int
team_hand_speed_long(PyObject *team, long *out)
{
    PyObject *hand = g(team, k_hand);
    if (!hand) return -1;
    PyObject *seq = PySequence_Fast(hand, "hand");
    Py_DECREF(hand);
    if (!seq) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    long best = 0;
    int any = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        long cs;
        if (card_speed_long(PySequence_Fast_GET_ITEM(seq, i), &cs) < 0) { Py_DECREF(seq); return -1; }
        if (!any || cs > best) best = cs;
        any = 1;
    }
    Py_DECREF(seq);
    *out = any ? best : 0;
    return 0;
}

static int
team_speed_long(PyObject *team, long *out)
{
    long s;
    if (team_hand_speed_long(team, &s) < 0) return -1;
    int hit = 0;
    if (team_has_eff_key(team, s_BURN_FULL, &hit) < 0) return -1;
    if (hit) s = (long)((double)s * 1.5);
    if (team_has_eff_key(team, s_AHHA_TIME, &hit) < 0) return -1;
    if (hit) s = (long)((double)s * 1.3);
    if (s < 1) s = 1;
    *out = s;
    return 0;
}

static PyObject *
ft_hand_speed(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    long v;
    if (team_hand_speed_long(team, &v) < 0) return NULL;
    return PyLong_FromLong(v);
}

static PyObject *
ft_speed(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    long v;
    if (team_speed_long(team, &v) < 0) return NULL;
    return PyLong_FromLong(v);
}

static PyObject *
ft_action_value(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    long v;
    if (team_speed_long(team, &v) < 0) return NULL;
    return PyFloat_FromDouble(1000.0 / (double)v);
}

static PyObject *
ft_shield_total(PyObject *team, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    long tot = 0;
    if (team_shield_total_impl(team, &tot) < 0) return NULL;
    return PyLong_FromLong(tot);
}


/* =====================================================================
 * 第七部分 D：Game.on_team_gain_cards 的 C 版（每摸一张牌都会调用，热点）
 * ===================================================================== */
static PyObject *s_charge, *s_clara, *s_on_gain_card, *s_clara_pg, *s_apply_aura;

static int
energy_mode_is_charge(PyObject *game, PyObject *card)
{
    PyObject *kit = kit_of(game, card);
    if (!kit) return -1;
    if (kit == Py_None || !PyDict_Check(kit)) { Py_DECREF(kit); return 0; }
    PyObject *v = PyDict_GetItemWithError(kit, s_energy_mode_k);
    Py_DECREF(kit);
    if (!v) {
        if (PyErr_Occurred()) return -1;
        return 0;
    }
    if (v == s_charge) return 1;
    int r = PyObject_RichCompareBool(v, s_charge, Py_EQ);
    return r;
}

static int
card_has_passive_trigger(PyObject *game, PyObject *card, PyObject *trig)
{
    PyObject *kit = kit_of(game, card);
    if (!kit) return -1;
    int found = 0;
    if (kit != Py_None && PyDict_Check(kit)) {
        PyObject *passives = PyDict_GetItemWithError(kit, s_passives);
        if (!passives && PyErr_Occurred()) { Py_DECREF(kit); return -1; }
        if (passives) {
            PyObject *seq = PySequence_Fast(passives, "passives");
            if (!seq) { Py_DECREF(kit); return -1; }
            Py_ssize_t pn = PySequence_Fast_GET_SIZE(seq);
            for (Py_ssize_t j = 0; j < pn; j++) {
                PyObject *p = PySequence_Fast_GET_ITEM(seq, j);
                if (!PyDict_Check(p)) { PyErr_SetString(PyExc_AttributeError, "p.get"); Py_DECREF(seq); Py_DECREF(kit); return -1; }
                PyObject *t = PyDict_GetItemWithError(p, s_trigger);
                if (!t) {
                    if (PyErr_Occurred()) { Py_DECREF(seq); Py_DECREF(kit); return -1; }
                    continue;
                }
                int eq = (t == trig) ? 1 : PyObject_RichCompareBool(t, trig, Py_EQ);
                if (eq < 0) { Py_DECREF(seq); Py_DECREF(kit); return -1; }
                if (eq) { found = 1; break; }
            }
            Py_DECREF(seq);
        }
    }
    Py_DECREF(kit);
    return found;
}

static PyObject *
on_team_gain_cards_impl(PyObject *game, PyObject *team, PyObject *cards)
{
    PyObject *hand = g(team, k_hand);
    if (!hand) return NULL;
    PyObject *hseq = PySequence_Fast(hand, "hand");
    Py_DECREF(hand);
    if (!hseq) return NULL;
    PyObject *cards_seq = PySequence_Fast(cards, "cards");
    if (!cards_seq) { Py_DECREF(hseq); return NULL; }
    Py_ssize_t ncards = PySequence_Fast_GET_SIZE(cards_seq);
    PyObject *four_n = PyLong_FromSsize_t(4 * ncards);
    if (!four_n) { Py_DECREF(hseq); Py_DECREF(cards_seq); return NULL; }
    Py_ssize_t hn = PySequence_Fast_GET_SIZE(hseq);
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PySequence_Fast_GET_ITEM(hseq, i);
        int isc = energy_mode_is_charge(game, c);
        if (isc < 0) goto fail;
        if (!isc) continue;
        PyObject *e = g(c, k_energy);
        if (!e) goto fail;
        PyObject *add = PyNumber_Add(e, four_n);
        Py_DECREF(e);
        if (!add) goto fail;
        long cap = 100;
        if (energy_cap_impl(game, c, &cap) < 0) { Py_DECREF(add); goto fail; }
        PyObject *capobj = PyLong_FromLong(cap);
        if (!capobj) { Py_DECREF(add); goto fail; }
        int lt = PyObject_RichCompareBool(add, capobj, Py_LT);
        if (lt < 0) { Py_DECREF(add); Py_DECREF(capobj); goto fail; }
        PyObject *newv = lt ? add : capobj;
        if (lt) Py_DECREF(capobj); else Py_DECREF(add);
        if (PyObject_SetAttr(c, k_energy, newv) < 0) { Py_DECREF(newv); goto fail; }
        Py_DECREF(newv);
    }
    /* n5 = sum(1 for c in cards if c.stars >= 5) */
    long n5 = 0;
    for (Py_ssize_t i = 0; i < ncards; i++) {
        PyObject *c = PySequence_Fast_GET_ITEM(cards_seq, i);
        PyObject *st = g(c, k_stars);
        if (!st) goto fail;
        int ge = PyObject_RichCompareBool(st, m_five, Py_GE);
        Py_DECREF(st);
        if (ge < 0) goto fail;
        if (ge) n5++;
    }
    if (n5) {
        PyObject *al = g(team, k_alive);
        if (!al) goto fail;
        int alive = PyObject_IsTrue(al);
        Py_DECREF(al);
        if (alive < 0) goto fail;
        if (alive) {
            PyObject *bound = PyObject_GetAttrString(game, "run_impl");
            if (!bound) goto fail;
            PyObject *hand2 = g(team, k_hand);
            if (!hand2) { Py_DECREF(bound); goto fail; }
            PyObject *h2 = PySequence_List(hand2);
            Py_DECREF(hand2);
            if (!h2) { Py_DECREF(bound); goto fail; }
            Py_ssize_t h2n = PyList_GET_SIZE(h2);
            for (Py_ssize_t i = 0; i < h2n; i++) {
                PyObject *c = PyList_GET_ITEM(h2, i);
                PyObject *key = g(c, k_key);
                if (!key) { Py_DECREF(h2); Py_DECREF(bound); goto fail; }
                int isc = (key == s_clara) ? 1 : PyObject_RichCompareBool(key, s_clara, Py_EQ);
                Py_DECREF(key);
                if (isc < 0) { Py_DECREF(h2); Py_DECREF(bound); goto fail; }
                if (!isc) continue;
                int hp = card_has_passive_trigger(game, c, s_on_gain_card);
                if (hp < 0) { Py_DECREF(h2); Py_DECREF(bound); goto fail; }
                if (!hp) continue;
                /* 再检查 c 仍在 team.hand 中？原代码是 list(team.hand) 快照，不做包含判断 */
                PyObject *targ = PyList_New(0);
                PyObject *argl = PyList_New(1);
                PyObject *n5obj = PyLong_FromLong(n5);
                if (!targ || !argl || !n5obj) { Py_XDECREF(targ); Py_XDECREF(argl); Py_XDECREF(n5obj); Py_DECREF(h2); Py_DECREF(bound); goto fail; }
                PyList_SET_ITEM(argl, 0, n5obj);
                PyObject *ca = PyTuple_Pack(10, team, c, s_clara_pg, targ, argl, s_passive_kind,
                                            Py_None, m_zero, Py_None, m_zero);
                Py_DECREF(targ); Py_DECREF(argl);
                if (!ca) { Py_DECREF(h2); Py_DECREF(bound); goto fail; }
                PyObject *r = PyObject_CallObject(bound, ca);
                Py_DECREF(ca);
                if (!r) { Py_DECREF(h2); Py_DECREF(bound); goto fail; }
                Py_DECREF(r);
            }
            Py_DECREF(h2);
            Py_DECREF(bound);
        }
    }
    /* for c in cards: self.apply_aura(team, c) */
    {
        Py_ssize_t cn = PySequence_Fast_GET_SIZE(cards_seq);
        for (Py_ssize_t i = 0; i < cn; i++) {
            PyObject *c = PySequence_Fast_GET_ITEM(cards_seq, i);
            PyObject *r = apply_aura_impl(game, team, c);
            if (!r) goto fail;
            Py_DECREF(r);
        }
    }
    Py_DECREF(four_n); Py_DECREF(hseq); Py_DECREF(cards_seq);
    Py_RETURN_NONE;
fail:
    Py_XDECREF(four_n); Py_XDECREF(hseq); Py_XDECREF(cards_seq);
    return NULL;
}


/* =====================================================================
 * 第八部分：Game.run_impl、CastContext host 方法（atk/draw/trm/eff_crt/
 *           eff_get/eff_clr/on_ret）的 C 版
 * ===================================================================== */
static PyObject *g_ctx_type = NULL, *g_vm_type = NULL, *g_vm_error = NULL, *g_inputs_dict = NULL;
static PyObject *g_float_zero = NULL;
static int g_in_self_hand, g_in_t1_hand, g_in_t2_hand, g_in_t3_hand, g_in_self_shield,
           g_in_self_energy, g_in_enemy_count, g_in_turn_skills, g_in_turn_damage,
           g_in_arg[4], g_in_self_sp, g_in_last_damage, g_in_last_hit;
static long g_trm_imm = 0, g_trm_fptr = 1;

static PyObject *s_digit_bonus, *s_last_damage_a, *s_last_hit_a, *s_rng, *s_ui, *s_impl_code,
    *s_run_instant, *s_hit_check, *s_add_effect, *s_clear_effects_on, *s_effect_meta_by_id,
    *s_apply_packet, *s_draw_cards, *s_grant_extra_turn, *s_resolve_mask_m, *s_say, *s_instant,
    *s_MUTATE, *s_dot1f, *s_plusd, *s_run, *s_game_a, *s_team_a, *s_caster_a, *s_targets_a,
    *s_args_a, *s_av_a, *s_mem_a, *s_effect_sum_m;

static int
mem_set_new(PyObject *mem, long idx, PyObject *val)
{
    if (PyList_Check(mem) && idx >= 0 && idx < PyList_GET_SIZE(mem)) {
        PyObject *old = PyList_GET_ITEM(mem, idx);
        PyList_SET_ITEM(mem, idx, val);
        Py_XDECREF(old);
        return 0;
    }
    PyObject *io = PyLong_FromLong(idx);
    if (!io) { Py_DECREF(val); return -1; }
    int r = PyObject_SetItem(mem, io, val);
    Py_DECREF(io);
    Py_DECREF(val);
    return r < 0 ? -1 : 0;
}

static int
mem_set_long(PyObject *mem, long idx, long v)
{
    PyObject *o = PyLong_FromLong(v);
    if (!o) return -1;
    return mem_set_new(mem, idx, o);
}

static int
acc_add(PyObject **acc, PyObject *piece)
{
    if (!piece) return -1;
    if (!*acc) { *acc = piece; return 0; }
    PyObject *n = PyUnicode_Concat(*acc, piece);
    Py_DECREF(*acc);
    Py_DECREF(piece);
    if (!n) { *acc = NULL; return -1; }
    *acc = n;
    return 0;
}

static int
acc_cstr(PyObject **acc, const char *cstr)
{
    return acc_add(acc, PyUnicode_FromString(cstr));
}

static int
acc_obj(PyObject **acc, PyObject *obj)
{
    PyObject *u = PyObject_Str(obj);
    if (!u) return -1;
    return acc_add(acc, u);
}

static PyObject *
ctx_say(PyObject *game, PyObject *msg)
{
    PyObject *ui = g(game, s_ui);
    if (!ui) return NULL;
    PyObject *say = g(ui, s_say);
    Py_DECREF(ui);
    if (!say) return NULL;
    PyObject *r = PyObject_CallFunctionObjArgs(say, msg, NULL);
    Py_DECREF(say);
    return r;
}

static PyObject *
fc_set_runtime(PyObject *self, PyObject *args)
{
    PyObject *ctxt, *vmt, *vmerr, *inputs;
    if (!PyArg_ParseTuple(args, "OOOO", &ctxt, &vmt, &vmerr, &inputs)) return NULL;
    Py_XSETREF(g_ctx_type, Py_NewRef(ctxt));
    Py_XSETREF(g_vm_type, Py_NewRef(vmt));
    Py_XSETREF(g_vm_error, Py_NewRef(vmerr));
    Py_XSETREF(g_inputs_dict, Py_NewRef(inputs));
    struct { const char *name; int *dst; } tab[] = {
        {"SELF_HAND", &g_in_self_hand}, {"T1_HAND", &g_in_t1_hand},
        {"T2_HAND", &g_in_t2_hand}, {"T3_HAND", &g_in_t3_hand},
        {"SELF_SHIELD", &g_in_self_shield}, {"SELF_ENERGY", &g_in_self_energy},
        {"ENEMY_COUNT", &g_in_enemy_count}, {"TURN_SKILLS", &g_in_turn_skills},
        {"TURN_DAMAGE", &g_in_turn_damage}, {"ARG0", &g_in_arg[0]},
        {"ARG1", &g_in_arg[1]}, {"ARG2", &g_in_arg[2]}, {"ARG3", &g_in_arg[3]},
        {"SELF_SP", &g_in_self_sp}, {"LAST_DAMAGE", &g_in_last_damage},
        {"LAST_HIT", &g_in_last_hit},
    };
    for (size_t i = 0; i < sizeof(tab) / sizeof(tab[0]); i++) {
        PyObject *v = PyDict_GetItemString(inputs, tab[i].name);
        if (!v) { PyErr_Format(PyExc_KeyError, "INPUTS missing %s", tab[i].name); return NULL; }
        long x = PyLong_AsLong(v);
        if (x == -1 && PyErr_Occurred()) return NULL;
        *tab[i].dst = (int)x;
    }
    Py_RETURN_NONE;
}

static PyObject *
fc_set_trm(PyObject *self, PyObject *args)
{
    long imm, fptr;
    if (!PyArg_ParseTuple(args, "ll", &imm, &fptr)) return NULL;
    g_trm_imm = imm; g_trm_fptr = fptr;
    Py_RETURN_NONE;
}

static int
reset_scratch_list(PyObject *mem)
{
    if (!PyList_Check(mem)) { PyErr_SetString(PyExc_TypeError, "mem must be list"); return -1; }
    Py_ssize_t n = PyList_GET_SIZE(mem);
    for (Py_ssize_t i = 0x80; i < 0xD0; i++) {
        if (i >= n) break;
        PyObject *old = PyList_GET_ITEM(mem, i);
        PyList_SET_ITEM(mem, i, Py_NewRef(m_zero));
        Py_XDECREF(old);
    }
    return 0;
}

static PyObject *
gm_run_impl(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[10] = {NULL, NULL, NULL, NULL, NULL, s_skill, Py_None, m_zero, Py_None, m_zero};
    unsigned char filled[10] = {0};
    static const char *names[10] = {"team", "caster", "impl", "targets", "args", "kind",
                                    "skill_def", "extra_bonus", "inputs_extra", "digit_bonus"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 10) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2] || !filled[3] || !filled[4]) {
        PyErr_SetString(PyExc_TypeError, "run_impl() missing args");
        return NULL;
    }
    PyObject *team = slots[0], *caster = slots[1], *impl = slots[2], *targets = slots[3],
             *targs = slots[4], *kind = slots[5], *skill_def = slots[6],
             *extra_bonus = slots[7], *inputs_extra = slots[8], *digit_bonus = slots[9];
    PyObject *ctx = NULL, *assets = NULL, *m_impl = NULL, *code_info = NULL, *code = NULL,
             *mem = NULL, *rng = NULL, *vm = NULL, *runm = NULL;
    ctx = PyObject_CallFunctionObjArgs(g_ctx_type, game, team, caster, kind, skill_def,
                                       targets, targs, extra_bonus, NULL);
    if (!ctx) return NULL;
    if (PyObject_SetAttr(ctx, s_digit_bonus, digit_bonus) < 0) goto fail;
    assets = g(game, s_assets_k);
    if (!assets) goto fail;
    code_info = am_impl_code_impl(assets, impl);
    Py_CLEAR(assets);
    if (!code_info) goto fail;
    if (code_info == Py_None) {
        Py_CLEAR(code_info);
        PyObject *msg = NULL;
        if (acc_cstr(&msg, "  [缺少实现 ") < 0 || acc_obj(&msg, impl) < 0 ||
            acc_cstr(&msg, "]") < 0) { Py_XDECREF(msg); goto fail; }
        PyObject *rr = ctx_say(game, msg);
        Py_DECREF(msg);
        if (!rr) goto fail;
        Py_DECREF(rr);
        return ctx;
    }
    {
        PyObject *seq = PySequence_Fast(code_info, "impl_code");
        if (!seq) goto fail;
        if (PySequence_Fast_GET_SIZE(seq) != 2) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "impl_code should be 2-tuple");
            goto fail;
        }
        code = Py_NewRef(PySequence_Fast_GET_ITEM(seq, 0));
        Py_DECREF(seq);
    }
    Py_CLEAR(code_info);
    mem = g(caster, k_mem);
    if (!mem) goto fail;
    /* SELF_HAND */
    {
        PyObject *hand = g(team, k_hand);
        if (!hand) goto fail;
        Py_ssize_t ln = PyObject_Size(hand);
        Py_DECREF(hand);
        if (ln < 0) goto fail;
        if (mem_set_long(mem, g_in_self_hand, (long)ln) < 0) goto fail;
    }
    /* T1..T3_HAND */
    {
        int idxs[3] = {g_in_t1_hand, g_in_t2_hand, g_in_t3_hand};
        for (int i = 0; i < 3; i++) {
            Py_ssize_t tl = PyObject_Length(targets);
            if (tl < 0) goto fail;
            PyObject *t = NULL;
            if (i < tl) {
                PyObject *ii = PyLong_FromLong(i);
                if (!ii) goto fail;
                t = PyObject_GetItem(targets, ii);
                Py_DECREF(ii);
                if (!t) goto fail;
            }
            long v = 0;
            if (t && t != Py_None) {
                PyObject *h = g(t, k_hand);
                if (!h) { Py_XDECREF(t); goto fail; }
                Py_ssize_t ln = PyObject_Size(h);
                Py_DECREF(h);
                if (ln < 0) { Py_XDECREF(t); goto fail; }
                v = (long)ln;
            }
            Py_XDECREF(t);
            if (mem_set_long(mem, idxs[i], v) < 0) goto fail;
        }
    }
    /* SELF_SHIELD */
    {
        long tot = 0;
        if (team_shield_total_impl(team, &tot) < 0) goto fail;
        if (mem_set_long(mem, g_in_self_shield, tot) < 0) goto fail;
    }
    /* SELF_ENERGY */
    {
        PyObject *e = g(caster, k_energy);
        if (!e) goto fail;
        PyObject *iv = PyNumber_Long(e);
        Py_DECREF(e);
        if (!iv) goto fail;
        if (mem_set_new(mem, g_in_self_energy, iv) < 0) goto fail;
    }
    /* ENEMY_COUNT */
    {
        PyObject *en = alive_enemies_impl(game, team);
        if (!en) goto fail;
        Py_ssize_t n = PyObject_Length(en);
        Py_DECREF(en);
        if (n < 0) goto fail;
        if (mem_set_long(mem, g_in_enemy_count, (long)n) < 0) goto fail;
    }
    /* TURN_SKILLS, TURN_DAMAGE (raw attrs) */
    {
        PyObject *v = g(team, k_turn_skills);
        if (!v) goto fail;
        if (mem_set_new(mem, g_in_turn_skills, v) < 0) goto fail;
        v = g(team, k_turn_damage);
        if (!v) goto fail;
        if (mem_set_new(mem, g_in_turn_damage, v) < 0) goto fail;
    }
    /* ARG0..3 */
    for (int i = 0; i < 4; i++) {
        Py_ssize_t al = PyObject_Length(targs);
        if (al < 0) goto fail;
        PyObject *iv;
        if (i < al) {
            PyObject *ii = PyLong_FromLong(i);
            if (!ii) goto fail;
            PyObject *a = PyObject_GetItem(targs, ii);
            Py_DECREF(ii);
            if (!a) goto fail;
            iv = PyNumber_Long(a);
            Py_DECREF(a);
            if (!iv) goto fail;
        } else {
            iv = Py_NewRef(m_zero);
        }
        if (mem_set_new(mem, g_in_arg[i], iv) < 0) goto fail;
    }
    /* SELF_SP */
    {
        PyObject *v = g(team, k_sp);
        if (!v) goto fail;
        if (mem_set_new(mem, g_in_self_sp, v) < 0) goto fail;
    }
    if (mem_set_long(mem, g_in_last_damage, 0) < 0) goto fail;
    if (mem_set_long(mem, g_in_last_hit, 0) < 0) goto fail;
    /* inputs_extra */
    if (inputs_extra != Py_None) {
        int tr = PyObject_IsTrue(inputs_extra);
        if (tr < 0) goto fail;
        if (tr) {
            PyObject *items = PyMapping_Items(inputs_extra);
            if (!items) goto fail;
            PyObject *seq = PySequence_Fast(items, "items");
            Py_DECREF(items);
            if (!seq) goto fail;
            Py_ssize_t ni = PySequence_Fast_GET_SIZE(seq);
            for (Py_ssize_t i = 0; i < ni; i++) {
                PyObject *kv = PySequence_Fast_GET_ITEM(seq, i);
                PyObject *k = PySequence_GetItem(kv, 0);
                PyObject *v = PySequence_GetItem(kv, 1);
                if (!k || !v) { Py_XDECREF(k); Py_XDECREF(v); Py_DECREF(seq); goto fail; }
                PyObject *idx = PyDict_GetItemWithError(g_inputs_dict, k);
                if (!idx) {
                    if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, k);
                    Py_DECREF(k); Py_DECREF(v); Py_DECREF(seq);
                    goto fail;
                }
                long ix = PyLong_AsLong(idx);
                if (ix == -1 && PyErr_Occurred()) { Py_DECREF(k); Py_DECREF(v); Py_DECREF(seq); goto fail; }
                PyObject *iv = PyNumber_Long(v);
                Py_DECREF(k); Py_DECREF(v);
                if (!iv) { Py_DECREF(seq); goto fail; }
                if (mem_set_new(mem, ix, iv) < 0) { Py_DECREF(seq); goto fail; }
            }
            Py_DECREF(seq);
        }
    }
    rng = g(game, s_rng);
    if (!rng) goto fail;
    if (reset_scratch_list(mem) < 0) goto fail;
    if (PyObject_SetAttr(ctx, s_mem_a, mem) < 0) goto fail;
    vm = NULL; runm = NULL;
    {
        PyObject *rr = vm_run_impl(code, mem, ctx, rng, 200000, 0);
        if (!rr) {
            PyObject *et, *ev, *tb;
            PyErr_Fetch(&et, &ev, &tb);
            PyErr_NormalizeException(&et, &ev, &tb);
            int isvm = et && g_vm_error && PyErr_GivenExceptionMatches(et, g_vm_error);
            if (isvm) {
                PyObject *msg = NULL;
                if (acc_cstr(&msg, "  [VM 错误 ") < 0 || acc_obj(&msg, impl) < 0 ||
                    acc_cstr(&msg, "] ") < 0 || acc_obj(&msg, ev) < 0) {
                    Py_XDECREF(msg);
                    Py_XDECREF(et); Py_XDECREF(ev); Py_XDECREF(tb);
                    goto fail;
                }
                PyObject *sr = ctx_say(game, msg);
                Py_DECREF(msg);
                Py_XDECREF(et); Py_XDECREF(ev); Py_XDECREF(tb);
                if (!sr) goto fail;
                Py_DECREF(sr);
            } else {
                PyErr_Restore(et, ev, tb);
                goto fail;
            }
        } else {
            Py_DECREF(rr);
        }
    }
    Py_XDECREF(vm); Py_XDECREF(runm); Py_XDECREF(rng); Py_XDECREF(mem); Py_XDECREF(code);
    return ctx;
fail:
    Py_XDECREF(vm); Py_XDECREF(runm); Py_XDECREF(rng); Py_XDECREF(mem); Py_XDECREF(code);
    Py_XDECREF(code_info); Py_XDECREF(m_impl); Py_XDECREF(assets);
    Py_XDECREF(ctx);
    return NULL;
}

/* ---------------- CastContext host 方法 ---------------- */

static PyObject *
cx_atk(PyObject *ctx, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[5] = {NULL, NULL, NULL, NULL, NULL}; unsigned char filled[5] = {0};
    static const char *names[5] = {"targets", "m", "n", "k", "pierce"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 5) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2] || !filled[3] || !filled[4]) {
        PyErr_SetString(PyExc_TypeError, "atk() missing args"); return NULL;
    }
    PyObject *game = g(ctx, s_game_a);
    if (!game) return NULL;
    PyObject *team = g(ctx, s_team_a);
    if (!team) { Py_DECREF(game); return NULL; }
    PyObject *ctargets = g(ctx, s_targets_a);
    if (!ctargets) { Py_DECREF(game); Py_DECREF(team); return NULL; }
    PyObject *resolved = resolve_mask_impl(game, team, ctargets, slots[0]);
    if (!resolved) { Py_DECREF(game); Py_DECREF(team); Py_DECREF(ctargets); return NULL; }
    PyObject *taunt = taunt_source_impl(game, team);
    if (!taunt) { Py_DECREF(resolved); Py_DECREF(game); Py_DECREF(team); Py_DECREF(ctargets); return NULL; }
    if (taunt != Py_None && PyList_GET_SIZE(resolved) > 0) {
        PyObject *newres = PyList_New(0);
        if (!newres) { Py_DECREF(taunt); Py_DECREF(resolved); Py_DECREF(game); Py_DECREF(team); Py_DECREF(ctargets); return NULL; }
        Py_ssize_t rn = PyList_GET_SIZE(resolved);
        for (Py_ssize_t i = 0; i < rn; i++) {
            PyObject *t = PyList_GET_ITEM(resolved, i);
            if (t == team) {
                if (PyList_Append(newres, t) < 0) goto atk_fail1;
            } else {
                int has = list_contains_impl(newres, taunt);
                if (has < 0) goto atk_fail1;
                if (!has) {
                    if (PyList_Append(newres, taunt) < 0) goto atk_fail1;
                }
            }
        }
        Py_DECREF(resolved);
        resolved = newres;
        goto atk_taunt_done;
    atk_fail1:
        Py_DECREF(newres); Py_DECREF(taunt); Py_DECREF(resolved);
        Py_DECREF(game); Py_DECREF(team); Py_DECREF(ctargets);
        return NULL;
    }
atk_taunt_done:
    Py_DECREF(taunt);
    long db = 0;
    {
        PyObject *dbo = g(ctx, s_digit_bonus);
        if (!dbo) goto atk_fail2;
        db = PyLong_AsLong(dbo);
        Py_DECREF(dbo);
        if (db == -1 && PyErr_Occurred()) goto atk_fail2;
    }
    long mm = PyLong_AsLong(slots[1]);
    if (mm == -1 && PyErr_Occurred()) goto atk_fail2;
    long nn = PyLong_AsLong(slots[2]);
    if (nn == -1 && PyErr_Occurred()) goto atk_fail2;
    long kk = PyLong_AsLong(slots[3]);
    if (kk == -1 && PyErr_Occurred()) goto atk_fail2;
    mm += db; nn += db; kk += db;
    int pierce = PyObject_IsTrue(slots[4]);
    if (pierce < 0) goto atk_fail2;
    long total = 0;
    Py_ssize_t rn = PyList_GET_SIZE(resolved);
    for (Py_ssize_t i = 0; i < rn; i++) {
        PyObject *t = PyList_GET_ITEM(resolved, i);
        PyObject *mo = PyLong_FromLong(mm), *no = PyLong_FromLong(nn), *ko = PyLong_FromLong(kk);
        if (!mo || !no || !ko) { Py_XDECREF(mo); Py_XDECREF(no); Py_XDECREF(ko); goto atk_fail2; }
        PyObject *r = apply_packet_impl(game, ctx, t, mo, no, ko, pierce);
        Py_DECREF(mo); Py_DECREF(no); Py_DECREF(ko);
        if (!r) goto atk_fail2;
        long dmg = PyLong_AsLong(r);
        Py_DECREF(r);
        if (dmg == -1 && PyErr_Occurred()) goto atk_fail2;
        total += dmg;
        PyObject *go = g(game, s_game_over);
        if (!go) goto atk_fail2;
        int over = PyObject_IsTrue(go);
        Py_DECREF(go);
        if (over < 0) goto atk_fail2;
        if (over) break;
    }
    {
        PyObject *tot = PyLong_FromLong(total);
        if (!tot) goto atk_fail2;
        if (PyObject_SetAttr(ctx, s_last_damage_a, tot) < 0) { Py_DECREF(tot); goto atk_fail2; }
        /* last_damage = total; mem[LAST_DAMAGE] = int(total) */
        PyObject *mem = g(ctx, s_mem_a);
        if (!mem) { Py_DECREF(tot); goto atk_fail2; }
        if (mem_set_new(mem, g_in_last_damage, tot) < 0) { Py_DECREF(mem); goto atk_fail2; }
        /* refresh hand counts */
        PyObject *al = g(team, k_alive);
        if (!al) { Py_DECREF(mem); goto atk_fail2; }
        int alive = PyObject_IsTrue(al);
        Py_DECREF(al);
        if (alive < 0) { Py_DECREF(mem); goto atk_fail2; }
        if (alive) {
            PyObject *hand = g(team, k_hand);
            if (!hand) { Py_DECREF(mem); goto atk_fail2; }
            Py_ssize_t ln = PyObject_Size(hand);
            Py_DECREF(hand);
            if (ln < 0) { Py_DECREF(mem); goto atk_fail2; }
            if (mem_set_long(mem, g_in_self_hand, (long)ln) < 0) { Py_DECREF(mem); goto atk_fail2; }
        }
        int idxs[3] = {g_in_t1_hand, g_in_t2_hand, g_in_t3_hand};
        for (int i = 0; i < 3; i++) {
            Py_ssize_t tl = PyObject_Length(ctargets);
            if (tl < 0) { Py_DECREF(mem); goto atk_fail2; }
            PyObject *t = NULL;
            if (i < tl) {
                PyObject *ii = PyLong_FromLong(i);
                if (!ii) { Py_DECREF(mem); goto atk_fail2; }
                t = PyObject_GetItem(ctargets, ii);
                Py_DECREF(ii);
                if (!t) { Py_DECREF(mem); goto atk_fail2; }
            }
            long v = 0;
            if (t && t != Py_None) {
                PyObject *h = g(t, k_hand);
                if (!h) { Py_XDECREF(t); Py_DECREF(mem); goto atk_fail2; }
                Py_ssize_t ln = PyObject_Size(h);
                Py_DECREF(h);
                if (ln < 0) { Py_XDECREF(t); Py_DECREF(mem); goto atk_fail2; }
                v = (long)ln;
            }
            Py_XDECREF(t);
            if (mem_set_long(mem, idxs[i], v) < 0) { Py_DECREF(mem); goto atk_fail2; }
        }
        Py_DECREF(mem);
    }
    Py_DECREF(resolved); Py_DECREF(game); Py_DECREF(team); Py_DECREF(ctargets);
    Py_RETURN_NONE;
atk_fail2:
    Py_DECREF(resolved); Py_DECREF(game); Py_DECREF(team); Py_DECREF(ctargets);
    return NULL;
}

static PyObject *
cx_draw(PyObject *ctx, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[2] = {NULL, NULL}; unsigned char filled[2] = {0};
    static const char *names[2] = {"targets", "count"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 2) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "draw() missing args"); return NULL; }
    PyObject *count = PyNumber_Long(slots[1]);
    if (!count) return NULL;
    int le = PyObject_RichCompareBool(count, m_zero, Py_LE);
    if (le < 0) { Py_DECREF(count); return NULL; }
    if (le) { Py_DECREF(count); Py_RETURN_NONE; }
    PyObject *game = g(ctx, s_game_a);
    if (!game) { Py_DECREF(count); return NULL; }
    PyObject *team = g(ctx, s_team_a);
    if (!team) { Py_DECREF(game); Py_DECREF(count); return NULL; }
    PyObject *ctargets = g(ctx, s_targets_a);
    if (!ctargets) { Py_DECREF(game); Py_DECREF(team); Py_DECREF(count); return NULL; }
    PyObject *resolved = resolve_mask_impl(game, team, ctargets, slots[0]);
    Py_DECREF(ctargets);
    if (!resolved) { Py_DECREF(game); Py_DECREF(team); Py_DECREF(count); return NULL; }
    PyObject *dc = g(game, s_draw_cards);
    if (!dc) { Py_DECREF(resolved); Py_DECREF(game); Py_DECREF(team); Py_DECREF(count); return NULL; }
    Py_ssize_t rn = PyList_GET_SIZE(resolved);
    for (Py_ssize_t i = 0; i < rn; i++) {
        PyObject *t = PyList_GET_ITEM(resolved, i);
        PyObject *r = PyObject_CallFunctionObjArgs(dc, t, count, NULL);
        if (!r) { Py_DECREF(dc); Py_DECREF(resolved); Py_DECREF(game); Py_DECREF(team); Py_DECREF(count); return NULL; }
        Py_DECREF(r);
    }
    Py_DECREF(dc); Py_DECREF(resolved); Py_DECREF(game); Py_DECREF(team); Py_DECREF(count);
    Py_RETURN_NONE;
}

static PyObject *
cx_eff_get(PyObject *ctx, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"eid"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "eff_get() missing eid"); return NULL; }
    PyObject *game = g(ctx, s_game_a);
    if (!game) return NULL;
    PyObject *assets = g(game, s_assets_k);
    Py_DECREF(game);
    if (!assets) return NULL;
    PyObject *em = g(assets, s_effect_meta_by_id);
    Py_DECREF(assets);
    if (!em) return NULL;
    PyObject *meta = PyObject_CallFunctionObjArgs(em, slots[0], NULL);
    Py_DECREF(em);
    if (!meta) return NULL;
    PyObject *key = PyDict_GetItemWithError(meta, k_key);
    if (!key) {
        if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, k_key);
        Py_DECREF(meta);
        return NULL;
    }
    Py_INCREF(key);
    Py_DECREF(meta);
    PyObject *team = g(ctx, s_team_a);
    if (!team) { Py_DECREF(key); return NULL; }
    PyObject *es = g(team, s_effect_sum_m);
    Py_DECREF(team);
    if (!es) { Py_DECREF(key); return NULL; }
    PyObject *v = PyObject_CallFunctionObjArgs(es, key, NULL);
    Py_DECREF(es); Py_DECREF(key);
    if (!v) return NULL;
    PyObject *iv = PyNumber_Long(v);
    Py_DECREF(v);
    return iv;
}

static PyObject *
cx_eff_clr(PyObject *ctx, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[3] = {NULL, NULL, NULL}; unsigned char filled[3] = {0};
    static const char *names[3] = {"mode", "targets", "eid"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 3) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2]) { PyErr_SetString(PyExc_TypeError, "eff_clr() missing args"); return NULL; }
    PyObject *game = g(ctx, s_game_a);
    if (!game) return NULL;
    PyObject *team = g(ctx, s_team_a);
    if (!team) { Py_DECREF(game); return NULL; }
    PyObject *ctargets = g(ctx, s_targets_a);
    if (!ctargets) { Py_DECREF(game); Py_DECREF(team); return NULL; }
    PyObject *resolved = resolve_mask_impl(game, team, ctargets, slots[1]);
    Py_DECREF(team); Py_DECREF(ctargets);
    if (!resolved) { Py_DECREF(game); return NULL; }
    PyObject *clr = g(game, s_clear_effects_on);
    Py_DECREF(game);
    if (!clr) { Py_DECREF(resolved); return NULL; }
    Py_ssize_t rn = PyList_GET_SIZE(resolved);
    for (Py_ssize_t i = 0; i < rn; i++) {
        PyObject *t = PyList_GET_ITEM(resolved, i);
        PyObject *r = PyObject_CallFunctionObjArgs(clr, t, slots[0], slots[2], ctx, NULL);
        if (!r) { Py_DECREF(clr); Py_DECREF(resolved); return NULL; }
        Py_DECREF(r);
    }
    Py_DECREF(clr); Py_DECREF(resolved);
    Py_RETURN_NONE;
}

static PyObject *
cx_eff_crt(PyObject *ctx, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[4] = {NULL, NULL, NULL, NULL}; unsigned char filled[4] = {0};
    static const char *names[4] = {"targets", "eid", "data", "duration"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 4) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2] || !filled[3]) { PyErr_SetString(PyExc_TypeError, "eff_crt() missing args"); return NULL; }
    PyObject *game = g(ctx, s_game_a);
    if (!game) return NULL;
    PyObject *team = g(ctx, s_team_a);
    if (!team) { Py_DECREF(game); return NULL; }
    PyObject *caster = g(ctx, s_caster_a);
    if (!caster) { Py_DECREF(game); Py_DECREF(team); return NULL; }
    PyObject *assets = g(game, s_assets_k);
    if (!assets) { Py_DECREF(game); Py_DECREF(team); Py_DECREF(caster); return NULL; }
    PyObject *em = g(assets, s_effect_meta_by_id);
    Py_DECREF(assets);
    if (!em) { Py_DECREF(game); Py_DECREF(team); Py_DECREF(caster); return NULL; }
    PyObject *meta = PyObject_CallFunctionObjArgs(em, slots[1], NULL);
    Py_DECREF(em);
    if (!meta) { Py_DECREF(game); Py_DECREF(team); Py_DECREF(caster); return NULL; }
    PyObject *key = PyDict_GetItemWithError(meta, k_key);
    if (!key) {
        if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, k_key);
        Py_DECREF(meta); Py_DECREF(game); Py_DECREF(team); Py_DECREF(caster);
        return NULL;
    }
    Py_INCREF(key);
    PyObject *ctargets = g(ctx, s_targets_a);
    if (!ctargets) { Py_DECREF(key); Py_DECREF(meta); Py_DECREF(game); Py_DECREF(team); Py_DECREF(caster); return NULL; }
    PyObject *resolved = resolve_mask_impl(game, team, ctargets, slots[0]);
    Py_DECREF(ctargets);
    if (!resolved) { Py_DECREF(key); Py_DECREF(meta); Py_DECREF(game); Py_DECREF(team); Py_DECREF(caster); return NULL; }
    PyObject *inst = PyDict_GetItemWithError(meta, s_instant);
    if (!inst && PyErr_Occurred()) { goto crt_fail; }
    int instant = 0;
    if (inst) {
        instant = PyObject_IsTrue(inst);
        if (instant < 0) goto crt_fail;
    }
    PyObject *mem = g(ctx, s_mem_a);
    if (!mem) goto crt_fail;
    if (instant) {
        PyObject *ri = g(game, s_run_instant);
        if (!ri) { Py_DECREF(mem); goto crt_fail; }
        PyObject *d1 = PyNumber_Long(slots[2]), *d2 = PyNumber_Long(slots[3]);
        if (!d1 || !d2) { Py_XDECREF(d1); Py_XDECREF(d2); Py_DECREF(ri); Py_DECREF(mem); goto crt_fail; }
        Py_ssize_t rn = PyList_GET_SIZE(resolved);
        for (Py_ssize_t i = 0; i < rn; i++) {
            PyObject *t = PyList_GET_ITEM(resolved, i);
            PyObject *r = PyObject_CallFunctionObjArgs(ri, ctx, key, t, d1, d2, NULL);
            if (!r) { Py_DECREF(d1); Py_DECREF(d2); Py_DECREF(ri); Py_DECREF(mem); goto crt_fail; }
            Py_DECREF(r);
        }
        Py_DECREF(d1); Py_DECREF(d2); Py_DECREF(ri);
        int ismut = (key == s_MUTATE) ? 1 : PyObject_RichCompareBool(key, s_MUTATE, Py_EQ);
        if (ismut < 0) { Py_DECREF(mem); goto crt_fail; }
        if (ismut) {
            PyObject *lh = g(ctx, s_last_hit_a);
            if (!lh) { Py_DECREF(mem); goto crt_fail; }
            if (mem_set_new(mem, g_in_last_hit, lh) < 0) { Py_DECREF(mem); goto crt_fail; }
        } else {
            if (PyObject_SetAttr(ctx, s_last_hit_a, m_one) < 0) { Py_DECREF(mem); goto crt_fail; }
            if (mem_set_new(mem, g_in_last_hit, Py_NewRef(m_one)) < 0) { Py_DECREF(mem); goto crt_fail; }
        }
        Py_DECREF(mem);
        goto crt_ok;
    }
    {
        PyObject *d1 = PyNumber_Long(slots[2]), *d2 = PyNumber_Long(slots[3]);
        if (!d1 || !d2) { Py_XDECREF(d1); Py_XDECREF(d2); Py_DECREF(mem); goto crt_fail; }
        Py_ssize_t rn = PyList_GET_SIZE(resolved);
        int all_ok = 1, applied_any = 0;
        for (Py_ssize_t i = 0; i < rn; i++) {
            PyObject *t = PyList_GET_ITEM(resolved, i);
            if (t != team) {
                int hit = 0;
                if (hit_check_impl(game, ctx, t, meta, &hit) < 0) { Py_DECREF(d1); Py_DECREF(d2); Py_DECREF(mem); goto crt_fail; }
                if (!hit) {
                    all_ok = 0;
                    PyObject *msg = NULL;
                    if (acc_cstr(&msg, "  ✗ ") < 0 || acc_obj(&msg, key) < 0 ||
                        acc_cstr(&msg, " 对 ") < 0) { Py_XDECREF(msg); Py_DECREF(d1); Py_DECREF(d2); Py_DECREF(mem); goto crt_fail; }
                    PyObject *nm = g(t, k_name);
                    if (!nm || acc_obj(&msg, nm) < 0 || acc_cstr(&msg, " 未命中") < 0) {
                        Py_XDECREF(nm); Py_XDECREF(msg); Py_DECREF(d1); Py_DECREF(d2); Py_DECREF(mem); goto crt_fail;
                    }
                    Py_DECREF(nm);
                    PyObject *sr = ctx_say(game, msg);
                    Py_DECREF(msg);
                    if (!sr) { Py_DECREF(d1); Py_DECREF(d2); Py_DECREF(mem); goto crt_fail; }
                    Py_DECREF(sr);
                    continue;
                }
            }
            PyObject *uid = g(caster, k_uid);
            PyObject *tid = g(team, k_tid);
            if (!uid || !tid) { Py_XDECREF(uid); Py_XDECREF(tid); Py_DECREF(d1); Py_DECREF(d2); Py_DECREF(mem); goto crt_fail; }
            PyObject *r = add_effect_impl(game, t, key, d1, d2, uid, tid);
            Py_DECREF(uid); Py_DECREF(tid);
            if (!r) { Py_DECREF(d1); Py_DECREF(d2); Py_DECREF(mem); goto crt_fail; }
            Py_DECREF(r);
            applied_any = 1;
        }
        Py_DECREF(d1); Py_DECREF(d2);
        long lh = (all_ok && applied_any) ? 1 : 0;
        PyObject *lho = PyLong_FromLong(lh);
        if (!lho) { Py_DECREF(mem); goto crt_fail; }
        if (PyObject_SetAttr(ctx, s_last_hit_a, lho) < 0) { Py_DECREF(lho); Py_DECREF(mem); goto crt_fail; }
        if (mem_set_new(mem, g_in_last_hit, lho) < 0) { Py_DECREF(mem); goto crt_fail; }
        Py_DECREF(mem);
    }
crt_ok:
    Py_DECREF(resolved); Py_DECREF(key); Py_DECREF(meta); Py_DECREF(game); Py_DECREF(team); Py_DECREF(caster);
    Py_RETURN_NONE;
crt_fail:
    Py_DECREF(resolved); Py_DECREF(key); Py_DECREF(meta); Py_DECREF(game); Py_DECREF(team); Py_DECREF(caster);
    return NULL;
}

static PyObject *
format_obj(PyObject *obj, PyObject *spec)
{
    return PyObject_Format(obj, spec);
}

static PyObject *
cx_trm(PyObject *ctx, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[4] = {NULL, NULL, NULL, NULL}; unsigned char filled[4] = {0};
    static const char *names[4] = {"scope", "selector", "kind", "value"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 4) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2] || !filled[3]) { PyErr_SetString(PyExc_TypeError, "trm() missing args"); return NULL; }
    long scope = PyLong_AsLong(slots[0]);
    if (scope == -1 && PyErr_Occurred()) return NULL;
    long selector = PyLong_AsLong(slots[1]);
    if (selector == -1 && PyErr_Occurred()) return NULL;
    long kind = PyLong_AsLong(slots[2]);
    if (kind == -1 && PyErr_Occurred()) return NULL;
    PyObject *value = slots[3];
    PyObject *game = g(ctx, s_game_a);
    if (!game) return NULL;
    PyObject *team = g(ctx, s_team_a);
    if (!team) { Py_DECREF(game); return NULL; }
    PyObject *pool = NULL;
    if (scope == 0) {
        pool = PyList_New(1);
        if (pool) PyList_SET_ITEM(pool, 0, Py_NewRef(team));
    } else if (scope == 1) {
        pool = alive_enemies_impl(game, team);
    } else {
        PyObject *teams = g(game, k_teams);
        if (!teams) { Py_DECREF(game); Py_DECREF(team); return NULL; }
        PyObject *seq = PySequence_Fast(teams, "teams");
        Py_DECREF(teams);
        if (!seq) { Py_DECREF(game); Py_DECREF(team); return NULL; }
        pool = PyList_New(0);
        Py_ssize_t tn = PySequence_Fast_GET_SIZE(seq);
        for (Py_ssize_t i = 0; pool && i < tn; i++) {
            PyObject *t = PySequence_Fast_GET_ITEM(seq, i);
            PyObject *al = g(t, k_alive);
            if (!al) { Py_CLEAR(pool); break; }
            int a = PyObject_IsTrue(al);
            Py_DECREF(al);
            if (a < 0) { Py_CLEAR(pool); break; }
            if (a && PyList_Append(pool, t) < 0) { Py_CLEAR(pool); break; }
        }
        Py_DECREF(seq);
    }
    Py_DECREF(team);
    if (!pool) { Py_DECREF(game); return NULL; }
    /* pool = [t for t in pool if t.alive] */
    {
        PyObject *f = PyList_New(0);
        if (!f) { Py_DECREF(pool); Py_DECREF(game); return NULL; }
        Py_ssize_t pn = PyList_GET_SIZE(pool);
        for (Py_ssize_t i = 0; i < pn; i++) {
            PyObject *t = PyList_GET_ITEM(pool, i);
            PyObject *al = g(t, k_alive);
            if (!al) { Py_DECREF(f); Py_DECREF(pool); Py_DECREF(game); return NULL; }
            int a = PyObject_IsTrue(al);
            Py_DECREF(al);
            if (a < 0) { Py_DECREF(f); Py_DECREF(pool); Py_DECREF(game); return NULL; }
            if (a && PyList_Append(f, t) < 0) { Py_DECREF(f); Py_DECREF(pool); Py_DECREF(game); return NULL; }
        }
        Py_DECREF(pool);
        pool = f;
    }
    if (PyList_GET_SIZE(pool) == 0) { Py_DECREF(pool); Py_DECREF(game); Py_RETURN_NONE; }
    PyObject *chosen = NULL;
    if (selector == 15) {
        chosen = Py_NewRef(pool);
    } else {
        long n = selector > 0 ? selector : 0;
        PyObject *ch = NULL;
        if (n) {
            Py_ssize_t pn = PyList_GET_SIZE(pool);
            Py_ssize_t take = (n < pn) ? (Py_ssize_t)n : pn;
            ch = PyList_GetSlice(pool, 0, take);
            if (ch && take < n && pn == 1) {
                PyObject *t0 = PyList_GET_ITEM(pool, 0);
                PyObject *rep = PyList_New((Py_ssize_t)n);
                if (rep) {
                    for (Py_ssize_t i = 0; i < (Py_ssize_t)n; i++) PyList_SET_ITEM(rep, i, Py_NewRef(t0));
                }
                Py_DECREF(ch);
                ch = rep;
            }
        } else {
            ch = PyList_New(0);
        }
        chosen = ch;
        if (!chosen) { Py_DECREF(pool); Py_DECREF(game); return NULL; }
    }
    Py_DECREF(pool);
    PyObject *seen = PyList_New(0);
    if (!seen) { Py_DECREF(chosen); Py_DECREF(game); return NULL; }
    PyObject *grant = NULL, *ui = NULL, *say = NULL;
    Py_ssize_t cn = PyList_GET_SIZE(chosen);
    int rc = 0;
    for (Py_ssize_t i = 0; i < cn && rc == 0; i++) {
        PyObject *t = PyList_GET_ITEM(chosen, i);
        int has = list_contains_impl(seen, t);
        if (has < 0) { rc = -1; break; }
        if (has) continue;
        if (PyList_Append(seen, t) < 0) { rc = -1; break; }
        if (kind == g_trm_imm) {
            if (!grant) grant = g(game, s_grant_extra_turn);
            if (!grant) { rc = -1; break; }
            PyObject *r = PyObject_CallFunctionObjArgs(grant, t, NULL);
            if (!r) { rc = -1; break; }
            Py_DECREF(r);
            PyObject *msg = NULL;
            PyObject *nm = g(t, k_name);
            if (!nm || acc_cstr(&msg, "  ⟳ ") < 0 || acc_obj(&msg, nm) < 0 ||
                acc_cstr(&msg, " 获得立即行动") < 0) { Py_XDECREF(nm); Py_XDECREF(msg); rc = -1; break; }
            Py_DECREF(nm);
            PyObject *sr = ctx_say(game, msg);
            Py_DECREF(msg);
            if (!sr) { rc = -1; break; }
            Py_DECREF(sr);
        } else if (kind == g_trm_fptr) {
            PyObject *av = g(t, k_av);
            if (!av) { rc = -1; break; }
            PyObject *fv = PyNumber_Float(value);
            if (!fv) { Py_DECREF(av); rc = -1; break; }
            PyObject *prod = PyNumber_Multiply(av, fv);
            Py_DECREF(av); Py_DECREF(fv);
            if (!prod) { rc = -1; break; }
            int gt = PyObject_RichCompareBool(prod, g_float_zero, Py_GT);
            if (gt < 0) { Py_DECREF(prod); rc = -1; break; }
            PyObject *newv;
            if (gt) newv = prod;
            else { newv = Py_NewRef(g_float_zero); Py_DECREF(prod); }
            if (PyObject_SetAttr(t, k_av, newv) < 0) { Py_DECREF(newv); rc = -1; break; }
            PyObject *fmt = format_obj(newv, s_dot1f);
            Py_DECREF(newv);
            if (!fmt) { rc = -1; break; }
            PyObject *msg = NULL;
            PyObject *nm = g(t, k_name);
            if (!nm || acc_cstr(&msg, "  ⏱ ") < 0 || acc_obj(&msg, nm) < 0 ||
                acc_cstr(&msg, " 行动值变为 ") < 0 || acc_add(&msg, fmt) < 0) {
                Py_XDECREF(nm); Py_XDECREF(msg); Py_DECREF(fmt); rc = -1; break;
            }
            Py_DECREF(nm);
            Py_DECREF(fmt);
            PyObject *sr = ctx_say(game, msg);
            Py_DECREF(msg);
            if (!sr) { rc = -1; break; }
            Py_DECREF(sr);
        } else {
            PyObject *iv = PyNumber_Long(value);
            if (!iv) { rc = -1; break; }
            PyObject *av = g(t, k_av);
            if (!av) { Py_DECREF(iv); rc = -1; break; }
            PyObject *sum = PyNumber_Add(av, iv);
            Py_DECREF(av);
            if (!sum) { Py_DECREF(iv); rc = -1; break; }
            int gt = PyObject_RichCompareBool(sum, g_float_zero, Py_GT);
            if (gt < 0) { Py_DECREF(sum); Py_DECREF(iv); rc = -1; break; }
            PyObject *newv;
            if (gt) newv = sum;
            else { newv = Py_NewRef(g_float_zero); Py_DECREF(sum); }
            if (PyObject_SetAttr(t, k_av, newv) < 0) { Py_DECREF(newv); Py_DECREF(iv); rc = -1; break; }
            PyObject *fmt = format_obj(newv, s_dot1f);
            Py_DECREF(newv);
            if (!fmt) { Py_DECREF(iv); rc = -1; break; }
            PyObject *plus = format_obj(iv, s_plusd);
            Py_DECREF(iv);
            if (!plus) { Py_DECREF(fmt); rc = -1; break; }
            PyObject *msg = NULL;
            PyObject *nm = g(t, k_name);
            if (!nm || acc_cstr(&msg, "  ⏱ ") < 0 || acc_obj(&msg, nm) < 0 ||
                acc_cstr(&msg, " 行动值 ") < 0 || acc_add(&msg, plus) < 0 ||
                acc_cstr(&msg, " → ") < 0 || acc_add(&msg, fmt) < 0) {
                Py_XDECREF(nm); Py_XDECREF(msg); Py_DECREF(plus); Py_DECREF(fmt); rc = -1; break;
            }
            Py_DECREF(nm);
            Py_DECREF(plus);
            Py_DECREF(fmt);
            PyObject *sr = ctx_say(game, msg);
            Py_DECREF(msg);
            if (!sr) { rc = -1; break; }
            Py_DECREF(sr);
        }
    }
    Py_XDECREF(grant); Py_XDECREF(seen); Py_XDECREF(chosen); Py_DECREF(game);
    if (rc < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *
cx_on_ret(PyObject *ctx, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    Py_RETURN_NONE;
}

/* CastContext.__init__ 的 C 实现 */
static PyObject *
cx_init(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[8] = {NULL};
    unsigned char filled[8] = {0};
    static const char *names[8] = {"game", "team", "caster", "kind", "skill_def",
                                   "targets", "args", "extra_bonus"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 8) < 0) return NULL;
    for (int i = 0; i < 4; i++) {
        if (!filled[i]) {
            PyErr_SetString(PyExc_TypeError, "CastContext.__init__() missing required args");
            return NULL;
        }
    }
    PyObject *game = slots[0], *team = slots[1], *caster = slots[2], *kind = slots[3];
    PyObject *skill_def = filled[4] ? slots[4] : Py_None;
    PyObject *targets_in = filled[5] ? slots[5] : Py_None;
    PyObject *args_in = filled[6] ? slots[6] : Py_None;
    PyObject *extra_bonus = filled[7] ? slots[7] : NULL;

    PyObject *sd_obj = NULL, *tg_obj = NULL, *ar_obj = NULL, *mem = NULL, *eb = NULL;
    PyObject *zero = NULL, *one = NULL;
    int t;

    t = PyObject_IsTrue(skill_def);
    if (t < 0) goto fail;
    if (t) { sd_obj = Py_NewRef(skill_def); }
    else { sd_obj = PyDict_New(); if (!sd_obj) goto fail; }

    t = PyObject_IsTrue(targets_in);
    if (t < 0) goto fail;
    if (t) { tg_obj = PySequence_List(targets_in); if (!tg_obj) goto fail; }
    else { tg_obj = PyList_New(0); if (!tg_obj) goto fail; }

    t = PyObject_IsTrue(args_in);
    if (t < 0) goto fail;
    if (t) { ar_obj = PySequence_List(args_in); if (!ar_obj) goto fail; }
    else { ar_obj = PyList_New(0); if (!ar_obj) goto fail; }

    mem = PyObject_GetAttr(caster, s_mem_a);
    if (!mem) goto fail;
    if (extra_bonus) { eb = Py_NewRef(extra_bonus); }
    else { eb = PyLong_FromLong(0); if (!eb) goto fail; }
    zero = PyLong_FromLong(0);
    one = PyLong_FromLong(1);
    if (!zero || !one) goto fail;

    if (PyObject_SetAttrString(self, "game", game) < 0) goto fail;
    if (PyObject_SetAttrString(self, "team", team) < 0) goto fail;
    if (PyObject_SetAttrString(self, "caster", caster) < 0) goto fail;
    if (PyObject_SetAttrString(self, "kind", kind) < 0) goto fail;
    if (PyObject_SetAttrString(self, "skill_def", sd_obj) < 0) goto fail;
    if (PyObject_SetAttrString(self, "targets", tg_obj) < 0) goto fail;
    if (PyObject_SetAttrString(self, "args", ar_obj) < 0) goto fail;
    if (PyObject_SetAttrString(self, "mem", mem) < 0) goto fail;
    if (PyObject_SetAttrString(self, "extra_bonus", eb) < 0) goto fail;
    if (PyObject_SetAttrString(self, "digit_bonus", zero) < 0) goto fail;
    if (PyObject_SetAttrString(self, "last_damage", zero) < 0) goto fail;
    if (PyObject_SetAttrString(self, "last_hit", one) < 0) goto fail;

    Py_DECREF(sd_obj); Py_DECREF(tg_obj); Py_DECREF(ar_obj);
    Py_DECREF(mem); Py_DECREF(eb); Py_DECREF(zero); Py_DECREF(one);
    Py_RETURN_NONE;
fail:
    Py_XDECREF(sd_obj); Py_XDECREF(tg_obj); Py_XDECREF(ar_obj);
    Py_XDECREF(mem); Py_XDECREF(eb); Py_XDECREF(zero); Py_XDECREF(one);
    return NULL;
}

static PyMethodDef ctx_methoddefs[] = {
    {"cx_init", (PyCFunction)(void(*)(void))cx_init, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"cx_atk", (PyCFunction)(void(*)(void))cx_atk, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"cx_draw", (PyCFunction)(void(*)(void))cx_draw, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"cx_trm", (PyCFunction)(void(*)(void))cx_trm, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"cx_eff_crt", (PyCFunction)(void(*)(void))cx_eff_crt, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"cx_eff_get", (PyCFunction)(void(*)(void))cx_eff_get, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"cx_eff_clr", (PyCFunction)(void(*)(void))cx_eff_clr, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"cx_on_ret", (PyCFunction)(void(*)(void))cx_on_ret, METH_FASTCALL | METH_KEYWORDS, NULL},
    {NULL, NULL, 0, NULL}};

static PyTypeObject CtxMixin = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_fastclone.CtxMixin",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_methods = ctx_methoddefs,
};


/* =====================================================================
 * 第八部分 B：小热点 —— reset_scratch / greedy_pick / Game._new_card / Assets.kit
 * ===================================================================== */
static PyObject *s_uid_counter, *s_char, *s_type_k, *s_init_mem, *s_kit_m, *s_random_m;

static PyObject *
fc_reset_scratch(PyObject *self, PyObject *args)
{
    PyObject *mem;
    if (!PyArg_ParseTuple(args, "O", &mem)) return NULL;
    if (PyList_Check(mem)) {
        Py_ssize_t n = PyList_GET_SIZE(mem);
        for (Py_ssize_t i = 0x80; i < 0xD0; i++) {
            if (i >= n) break;
            PyObject *old = PyList_GET_ITEM(mem, i);
            PyList_SET_ITEM(mem, i, Py_NewRef(m_zero));
            Py_XDECREF(old);
        }
        Py_RETURN_NONE;
    }
    for (long i = 0x80; i < 0xD0; i++) {
        PyObject *io = PyLong_FromLong(i);
        if (!io) return NULL;
        int r = PyObject_SetItem(mem, io, m_zero);
        Py_DECREF(io);
        if (r < 0) return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *
fc_greedy_pick(PyObject *self, PyObject *args)
{
    PyObject *game, *team, *actions, *acted_obj, *rng, *skip;
    if (!PyArg_ParseTuple(args, "OOOOOO", &game, &team, &actions, &acted_obj, &rng, &skip)) return NULL;
    int zero = PyObject_RichCompareBool(acted_obj, m_zero, Py_EQ);
    if (zero < 0) return NULL;
    if (zero) {
        PyObject *rm = g(rng, s_random_m);
        if (!rm) return NULL;
        PyObject *rv = PyObject_CallNoArgs(rm);
        Py_DECREF(rm);
        if (!rv) return NULL;
        int lt = PyObject_RichCompareBool(rv, skip, Py_LT);
        Py_DECREF(rv);
        if (lt < 0) return NULL;
        if (lt) Py_RETURN_NONE;
    }
    PyObject *pool = PyList_New(0);
    if (!pool) return NULL;
    PyObject *seq = PySequence_Fast(actions, "actions");
    if (!seq) { Py_DECREF(pool); return NULL; }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *a = PySequence_Fast_GET_ITEM(seq, i);
        PyObject *ue = g(a, s_use_energy);
        if (!ue) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) { Py_DECREF(seq); Py_DECREF(pool); return NULL; }
            PyErr_Clear();
            ue = Py_NewRef(m_zero);
        }
        int tr = PyObject_IsTrue(ue);
        Py_DECREF(ue);
        if (tr < 0) { Py_DECREF(seq); Py_DECREF(pool); return NULL; }
        if (!tr) {
            if (PyList_Append(pool, a) < 0) { Py_DECREF(seq); Py_DECREF(pool); return NULL; }
        }
    }
    PyObject *best = NULL, *best_score = NULL;
    PyObject *iterable = PyList_GET_SIZE(pool) > 0 ? pool : seq;
    PyObject *it = PyObject_GetIter(iterable);
    if (!it) { Py_DECREF(seq); Py_DECREF(pool); return NULL; }
    PyObject *item;
    while ((item = PyIter_Next(it)) != NULL) {
        PyObject *sc = static_score_impl(game, team, item);
        if (!sc) { Py_DECREF(item); Py_DECREF(it); Py_XDECREF(best); Py_XDECREF(best_score); Py_DECREF(seq); Py_DECREF(pool); return NULL; }
        int better = 0;
        if (!best) better = 1;
        else {
            better = PyObject_RichCompareBool(sc, best_score, Py_GT);
            if (better < 0) { Py_DECREF(sc); Py_DECREF(item); Py_DECREF(it); Py_XDECREF(best); Py_XDECREF(best_score); Py_DECREF(seq); Py_DECREF(pool); return NULL; }
        }
        if (better) {
            Py_XDECREF(best_score);
            Py_XDECREF(best);
            best = Py_NewRef(item);
            best_score = sc;
        } else {
            Py_DECREF(sc);
        }
        Py_DECREF(item);
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) { Py_XDECREF(best); Py_XDECREF(best_score); Py_DECREF(seq); Py_DECREF(pool); return NULL; }
    Py_XDECREF(best_score);
    Py_DECREF(seq); Py_DECREF(pool);
    if (!best) {
        PyErr_SetString(PyExc_ValueError, "max() arg is an empty sequence");
        return NULL;
    }
    return best;
}

static PyObject *
gm_new_card(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[2] = {NULL, Py_None}; unsigned char filled[2] = {0};
    static const char *names[2] = {"key", "uid"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 2) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "new_card() missing key"); return NULL; }
    PyObject *key = slots[0], *uid_arg = slots[1];
    if (!g_card_type) { PyErr_SetString(PyExc_RuntimeError, "Card type not registered"); return NULL; }
    PyObject *assets = g(game, s_assets_k);
    if (!assets) return NULL;
    PyObject *ch = g(assets, s_char);
    if (!ch) { Py_DECREF(assets); return NULL; }
    PyObject *info = PyObject_CallFunctionObjArgs(ch, key, NULL);
    Py_DECREF(ch);
    if (!info) { Py_DECREF(assets); return NULL; }
    PyObject *cnt = g(game, s_uid_counter);
    if (!cnt) { Py_DECREF(info); Py_DECREF(assets); return NULL; }
    PyObject *newcnt = PyNumber_Add(cnt, m_one);
    Py_DECREF(cnt);
    if (!newcnt) { Py_DECREF(info); Py_DECREF(assets); return NULL; }
    if (PyObject_SetAttr(game, s_uid_counter, newcnt) < 0) { Py_DECREF(newcnt); Py_DECREF(info); Py_DECREF(assets); return NULL; }
    PyObject *uid = (uid_arg == Py_None) ? Py_NewRef(newcnt) : Py_NewRef(uid_arg);
    Py_DECREF(newcnt);
    PyObject *name = PyDict_GetItemWithError(info, k_name);
    PyObject *typ = PyDict_GetItemWithError(info, s_type_k);
    PyObject *path = PyDict_GetItemWithError(info, k_path);
    PyObject *stars = PyDict_GetItemWithError(info, k_stars);
    if (!name || !typ || !path || !stars) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_KeyError, "char info");
        Py_DECREF(uid); Py_DECREF(info); Py_DECREF(assets);
        return NULL;
    }
    Py_INCREF(name); Py_INCREF(typ); Py_INCREF(path); Py_INCREF(stars);
    Py_DECREF(info);
    PyObject *starsobj = PyNumber_Long(stars);
    Py_DECREF(stars);
    if (!starsobj) { Py_DECREF(uid); Py_DECREF(name); Py_DECREF(typ); Py_DECREF(path); Py_DECREF(assets); return NULL; }
    PyObject *card = PyObject_CallFunctionObjArgs(g_card_type, uid, key, name, typ, path, starsobj, NULL);
    Py_DECREF(uid); Py_DECREF(name); Py_DECREF(typ); Py_DECREF(path); Py_DECREF(starsobj);
    if (!card) { Py_DECREF(assets); return NULL; }
    PyObject *kit = NULL;
    {
        PyObject *kitm = g(assets, s_kit_m);
        Py_DECREF(assets);
        if (!kitm) { Py_DECREF(card); return NULL; }
        kit = PyObject_CallFunctionObjArgs(kitm, key, NULL);
        Py_DECREF(kitm);
        if (!kit) { Py_DECREF(card); return NULL; }
    }
    PyObject *init_mem = PyDict_GetItemWithError(kit, s_init_mem);
    if (!init_mem && PyErr_Occurred()) { Py_DECREF(kit); Py_DECREF(card); return NULL; }
    if (init_mem) {
        Py_INCREF(init_mem);
        Py_DECREF(kit);
        PyObject *items = PyMapping_Items(init_mem);
        Py_DECREF(init_mem);
        if (!items) { Py_DECREF(card); return NULL; }
        PyObject *iseq = PySequence_Fast(items, "items");
        Py_DECREF(items);
        if (!iseq) { Py_DECREF(card); return NULL; }
        PyObject *mem = g(card, k_mem);
        if (!mem) { Py_DECREF(iseq); Py_DECREF(card); return NULL; }
        Py_ssize_t ni = PySequence_Fast_GET_SIZE(iseq);
        for (Py_ssize_t i = 0; i < ni; i++) {
            PyObject *kv = PySequence_Fast_GET_ITEM(iseq, i);
            PyObject *addr = PySequence_GetItem(kv, 0);
            PyObject *val = PySequence_GetItem(kv, 1);
            if (!addr || !val) { Py_XDECREF(addr); Py_XDECREF(val); Py_DECREF(mem); Py_DECREF(iseq); Py_DECREF(card); return NULL; }
            PyObject *iv = PyNumber_Long(addr);
            Py_DECREF(addr);
            if (!iv) { Py_DECREF(val); Py_DECREF(mem); Py_DECREF(iseq); Py_DECREF(card); return NULL; }
            long ix = PyLong_AsLong(iv);
            Py_DECREF(iv);
            if (ix == -1 && PyErr_Occurred()) { Py_DECREF(val); Py_DECREF(mem); Py_DECREF(iseq); Py_DECREF(card); return NULL; }
            if (mem_set_new(mem, ix, val) < 0) { Py_DECREF(mem); Py_DECREF(iseq); Py_DECREF(card); return NULL; }
        }
        Py_DECREF(mem);
        Py_DECREF(iseq);
    } else {
        Py_DECREF(kit);
    }
    return card;
}

/* Assets.kit(key) 的 C 描述符 */
static PyObject *
am_kit(PyObject *assets, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[1] = {NULL}; unsigned char filled[1] = {0};
    static const char *names[1] = {"key"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 1) < 0) return NULL;
    if (!filled[0]) { PyErr_SetString(PyExc_TypeError, "kit() missing key"); return NULL; }
    PyObject *kits = g(assets, k_kits_str);
    if (!kits) return NULL;
    PyObject *kit = PyDict_GetItemWithError(kits, slots[0]);
    PyObject *r;
    if (kit) r = Py_NewRef(kit);
    else if (PyErr_Occurred()) r = NULL;
    else r = PyDict_New();
    Py_DECREF(kits);
    return r;
}

static PyObject *s2_programs;

static PyObject *
am_impl_code_impl(PyObject *assets, PyObject *impl)
{
    int tr = PyObject_IsTrue(impl);
    if (tr < 0) return NULL;
    if (!tr) Py_RETURN_NONE;
    if (!PyUnicode_Check(impl)) { PyErr_SetString(PyExc_TypeError, "impl must be str"); return NULL; }
    Py_ssize_t len = PyUnicode_GET_LENGTH(impl);
    Py_ssize_t idx = PyUnicode_FindChar(impl, ':', 0, len, 1);
    if (idx == -2) return NULL;
    if (idx == -1) Py_RETURN_NONE;
    PyObject *unit = PyUnicode_Substring(impl, 0, idx);
    if (!unit) return NULL;
    PyObject *func = PyUnicode_Substring(impl, idx + 1, len);
    if (!func) { Py_DECREF(unit); return NULL; }
    PyObject *programs = g(assets, s2_programs);
    if (!programs) { Py_DECREF(unit); Py_DECREF(func); return NULL; }
    PyObject *prog = NULL;
    if (PyDict_Check(programs)) {
        PyObject *pv = PyDict_GetItemWithError(programs, unit);
        if (pv) prog = Py_NewRef(pv);
        else if (PyErr_Occurred()) { Py_DECREF(programs); Py_DECREF(unit); Py_DECREF(func); return NULL; }
    } else {
        PyObject *getm = PyObject_GetAttrString(programs, "get");
        if (!getm) { Py_DECREF(programs); Py_DECREF(unit); Py_DECREF(func); return NULL; }
        prog = PyObject_CallFunctionObjArgs(getm, unit, NULL);
        Py_DECREF(getm);
        if (!prog) { Py_DECREF(programs); Py_DECREF(unit); Py_DECREF(func); return NULL; }
    }
    Py_DECREF(programs);
    Py_DECREF(unit);
    if (!prog) { Py_DECREF(func); Py_RETURN_NONE; }
    int ptruth = PyObject_IsTrue(prog);
    if (ptruth <= 0) { Py_DECREF(prog); if (ptruth < 0) { Py_DECREF(func); return NULL; } Py_DECREF(func); Py_RETURN_NONE; }
    int has = PyDict_Check(prog) ? PyDict_Contains(prog, func) : PySequence_Contains(prog, func);
    if (has < 0) { Py_DECREF(prog); Py_DECREF(func); return NULL; }
    if (!has) { Py_DECREF(prog); Py_DECREF(func); Py_RETURN_NONE; }
    PyObject *words = PyObject_GetItem(prog, func);
    Py_DECREF(prog);
    if (!words) { Py_DECREF(func); return NULL; }
    PyObject *res = PyTuple_Pack(2, words, func);
    Py_DECREF(words); Py_DECREF(func);
    return res;
}

static PyObject *
am_impl_code(PyObject *assets, PyObject *impl)
{
    return am_impl_code_impl(assets, impl);
}

static PyMethodDef assets_methoddefs[] = {
    {"am_kit", (PyCFunction)(void(*)(void))am_kit, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"impl_code", (PyCFunction)am_impl_code, METH_O, NULL},
    {NULL, NULL, 0, NULL}};

static PyTypeObject AssetsMixin = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_fastclone.AssetsMixin",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_methods = assets_methoddefs,
};

/* =====================================================================
 * 第九部分：引擎热点 C 化（draw_cards / apply_aura / add_effect 周边 /
 *           _discard_cards / _random_discard / on_team_lose_cards /
 *           _absorb_shield / damage_bonus_pct / apply_packet）
 * ===================================================================== */
static PyObject *s2_auto, *s2_aura, *s2_BASIC_UP, *s2_BASIC_FLAT, *s2_SW_AMP, *s2_SPARK,
    *s2_extra_bonus, *s2_sample, *s2_shuffle, *s2_ask_cards, *s2_prompt,
    *s2_gamble_times_m, *s2_handle_death_m, *s2_discard, *s2_deck_bottom,
    *s2_comma_space, *s2_choose_hand_m, *s2_hand;

static int
say_and_free(PyObject *game, PyObject *msg)
{
    if (!msg) return -1;
    PyObject *r = ctx_say(game, msg);
    Py_DECREF(msg);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

static int
acc_ll(PyObject **acc, long long x)
{
    PyObject *t = PyLong_FromLongLong(x);
    if (!t) return -1;
    int rc = acc_obj(acc, t);
    Py_DECREF(t);
    return rc;
}

/* list.remove(x) 等价（按顺序第一个 == x 的元素） */
static int
py_list_remove(PyObject *lst, PyObject *obj)
{
    Py_ssize_t n = PyList_GET_SIZE(lst);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *it = PyList_GET_ITEM(lst, i);
        int eq;
        if (it == obj) eq = 1;
        else {
            eq = PyObject_RichCompareBool(it, obj, Py_EQ);
            if (eq < 0) return -1;
        }
        if (eq) return PySequence_DelItem(lst, i);
    }
    PyErr_SetString(PyExc_ValueError, "list.remove(x): x not in list");
    return -1;
}

/* a.extend(b) */
static int
list_extend_fast(PyObject *a, PyObject *b)
{
    if (PyList_Check(a) && PyList_Check(b)) {
        Py_ssize_t na = PyList_GET_SIZE(a);
        return PyList_SetSlice(a, na, na, b);
    }
    PyObject *r = PyObject_CallMethod(a, "extend", "O", b);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

static int
obj_to_ll(PyObject *v, long long *out)
{
    if (PyLong_Check(v)) {
        long long x = PyLong_AsLongLong(v);
        if (x == -1 && PyErr_Occurred()) return -1;
        *out = x;
        return 0;
    }
    PyObject *n = PyNumber_Long(v);
    if (!n) return -1;
    long long x = PyLong_AsLongLong(n);
    Py_DECREF(n);
    if (x == -1 && PyErr_Occurred()) return -1;
    *out = x;
    return 0;
}

static int
get_ll_attr(PyObject *o, PyObject *k, long long *out)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    int rc = obj_to_ll(v, out);
    Py_DECREF(v);
    return rc;
}

static int
get_bool_attr(PyObject *o, PyObject *k, int *out)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    int t = PyObject_IsTrue(v);
    Py_DECREF(v);
    if (t < 0) return -1;
    *out = t;
    return 0;
}

static int
set_ll_attr(PyObject *o, PyObject *k, long long x)
{
    PyObject *v = PyLong_FromLongLong(x);
    if (!v) return -1;
    int rc = PyObject_SetAttr(o, k, v);
    Py_DECREF(v);
    return rc;
}

/* 取对象的 str 属性并返回 UTF-8 指针（对象仍在，指针有效）；返回 NULL 表示出错。
   返回时 *holder 持有该字符串引用，调用方负责 DECREF。 */
static const char *
get_utf8_attr(PyObject *o, PyObject *k, PyObject **holder)
{
    PyObject *v = g(o, k);
    if (!v) return NULL;
    const char *s = PyUnicode_AsUTF8(v);
    if (!s) { Py_DECREF(v); return NULL; }
    *holder = v;
    return s;
}

static PyObject *
join_card_names(PyObject *cards)
{
    PyObject *names = PyList_New(0);
    if (!names) return NULL;
    Py_ssize_t n = PyList_Check(cards) ? PyList_GET_SIZE(cards) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *c = PyList_GET_ITEM(cards, i);
        PyObject *nm = g(c, k_name);
        if (!nm) { Py_DECREF(names); return NULL; }
        int rc = PyList_Append(names, nm);
        Py_DECREF(nm);
        if (rc < 0) { Py_DECREF(names); return NULL; }
    }
    PyObject *res = PyUnicode_Join(s2_comma_space, names);
    Py_DECREF(names);
    return res;
}

/* apply_aura(self, team, card) -> None */
static PyObject *
apply_aura_impl(PyObject *game, PyObject *team, PyObject *card)
{
    PyObject *kit = kit_of(game, card);
    if (!kit) return NULL;
    PyObject *auras = NULL;
    if (kit != Py_None && PyDict_Check(kit)) {
        PyObject *tmp = PyDict_GetItemWithError(kit, s2_aura);
        if (tmp) auras = Py_NewRef(tmp);
        else if (PyErr_Occurred()) { Py_DECREF(kit); return NULL; }
    }
    Py_DECREF(kit);
    if (!auras) Py_RETURN_NONE;
    int at = PyObject_IsTrue(auras);
    if (at < 0) { Py_DECREF(auras); return NULL; }
    if (!at) { Py_DECREF(auras); Py_RETURN_NONE; }

    PyObject *uid = g(card, k_uid);
    if (!uid) { Py_DECREF(auras); return NULL; }
    PyObject *applied = g(team, k_aura_applied);
    if (!applied) { Py_DECREF(uid); Py_DECREF(auras); return NULL; }
    int has;
    if (PySet_Check(applied)) has = PySet_Contains(applied, uid);
    else has = PySequence_Contains(applied, uid);
    if (has < 0) { Py_DECREF(uid); Py_DECREF(applied); Py_DECREF(auras); return NULL; }
    if (has) { Py_DECREF(uid); Py_DECREF(applied); Py_DECREF(auras); Py_RETURN_NONE; }
    if (PySet_Check(applied)) {
        if (PySet_Add(applied, uid) < 0) { Py_DECREF(uid); Py_DECREF(applied); Py_DECREF(auras); return NULL; }
    } else {
        PyObject *r = PyObject_CallMethod(applied, "add", "O", uid);
        if (!r) { Py_DECREF(uid); Py_DECREF(applied); Py_DECREF(auras); return NULL; }
        Py_DECREF(r);
    }
    Py_DECREF(applied);

    PyObject *tid = g(team, k_tid);
    if (!tid) { Py_DECREF(uid); Py_DECREF(auras); return NULL; }
    PyObject *bound = PyObject_GetAttrString(game, "add_effect");
    if (!bound) { Py_DECREF(tid); Py_DECREF(uid); Py_DECREF(auras); return NULL; }
    PyObject *seq = PySequence_Fast(auras, "auras");
    Py_DECREF(auras);
    if (!seq) { Py_DECREF(bound); Py_DECREF(tid); Py_DECREF(uid); return NULL; }
    Py_ssize_t an = PySequence_Fast_GET_SIZE(seq);
    PyObject *rc = NULL;
    for (Py_ssize_t i = 0; i < an; i++) {
        PyObject *a = PySequence_Fast_GET_ITEM(seq, i);
        if (!PyDict_Check(a)) {
            PyErr_SetString(PyExc_AttributeError, "a.get");
            goto aura_fail;
        }
        PyObject *key = PyDict_GetItemWithError(a, k_key);
        if (!key) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_KeyError, "key");
            goto aura_fail;
        }
        PyObject *d0 = PyDict_GetItemWithError(a, k_data);
        PyObject *dur0 = PyDict_GetItemWithError(a, k_duration);
        if (PyErr_Occurred()) goto aura_fail;
        PyObject *dobj = PyNumber_Long(d0 ? d0 : m_zero);
        PyObject *durobj = PyNumber_Long(dur0 ? dur0 : m_zero);
        if (!dobj || !durobj) { Py_XDECREF(dobj); Py_XDECREF(durobj); goto aura_fail; }
        rc = PyObject_CallFunctionObjArgs(bound, team, key, dobj, durobj, uid, tid, NULL);
        Py_DECREF(dobj); Py_DECREF(durobj);
        if (!rc) goto aura_fail;
        Py_DECREF(rc);
        rc = NULL;
    }
    Py_DECREF(seq); Py_DECREF(bound); Py_DECREF(tid); Py_DECREF(uid);
    Py_RETURN_NONE;
aura_fail:
    Py_XDECREF(rc);
    Py_DECREF(seq); Py_DECREF(bound); Py_DECREF(tid); Py_DECREF(uid);
    return NULL;
}

/* ---- _ensure_deck ---- */
static int
ensure_deck_impl(PyObject *game)
{
    PyObject *deck = g(game, k_deck);
    if (!deck) return -1;
    int dt = PyObject_IsTrue(deck);
    Py_DECREF(deck);
    if (dt < 0) return -1;
    if (dt) return 0;
    PyObject *disc = g(game, k_discard_pile);
    if (!disc) return -1;
    int dt2 = PyObject_IsTrue(disc);
    if (dt2 <= 0) { Py_DECREF(disc); return dt2 < 0 ? -1 : 0; }
    PyObject *newdeck = PySequence_List(disc);
    if (!newdeck) { Py_DECREF(disc); return -1; }
    if (PyObject_SetAttr(game, k_deck, newdeck) < 0) { Py_DECREF(newdeck); Py_DECREF(disc); return -1; }
    if (PyList_Check(disc)) {
        if (PyList_SetSlice(disc, 0, PyList_GET_SIZE(disc), NULL) < 0) { Py_DECREF(newdeck); Py_DECREF(disc); return -1; }
    } else {
        PyObject *cr = PyObject_CallMethod(disc, "clear", NULL);
        if (!cr) { Py_DECREF(newdeck); Py_DECREF(disc); return -1; }
        Py_DECREF(cr);
    }
    Py_DECREF(disc);
    PyObject *rng = g(game, s_rng);
    if (!rng) { Py_DECREF(newdeck); return -1; }
    PyObject *shuf = g(rng, s2_shuffle);
    Py_DECREF(rng);
    if (!shuf) { Py_DECREF(newdeck); return -1; }
    PyObject *rr = PyObject_CallFunctionObjArgs(shuf, newdeck, NULL);
    Py_DECREF(shuf);
    Py_DECREF(newdeck);
    if (!rr) return -1;
    Py_DECREF(rr);
    return 0;
}

static PyObject *
gm__ensure_deck(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    if (nargs != 0 || (kwnames && PyTuple_GET_SIZE(kwnames) != 0)) {
        PyErr_SetString(PyExc_TypeError, "_ensure_deck() takes no arguments");
        return NULL;
    }
    if (ensure_deck_impl(game) < 0) return NULL;
    Py_RETURN_NONE;
}

/* ---- draw_cards(self, team, n, silent=False) ---- */
static PyObject *
draw_cards_impl(PyObject *game, PyObject *team, PyObject *n_obj, int silent)
{
    int alive = 0;
    if (get_bool_attr(team, k_alive, &alive) < 0) return NULL;
    if (!alive) return PyList_New(0);
    int nle0 = PyObject_RichCompareBool(n_obj, m_zero, Py_LE);
    if (nle0 < 0) return NULL;
    if (nle0) return PyList_New(0);
    PyObject *nint = PyNumber_Long(n_obj);
    if (!nint) return NULL;
    long long count = PyLong_AsLongLong(nint);
    Py_DECREF(nint);
    if (count == -1 && PyErr_Occurred()) return NULL;
    PyObject *gained = PyList_New(0);
    if (!gained) return NULL;
    for (long long i = 0; i < count; i++) {
        if (ensure_deck_impl(game) < 0) { Py_DECREF(gained); return NULL; }
        PyObject *deck = g(game, k_deck);
        if (!deck) { Py_DECREF(gained); return NULL; }
        int dtruth = PyObject_IsTrue(deck);
        if (dtruth < 0) { Py_DECREF(deck); Py_DECREF(gained); return NULL; }
        if (!dtruth) { Py_DECREF(deck); break; }
        PyObject *item = NULL;
        if (PyList_Check(deck)) {
            Py_ssize_t sz = PyList_GET_SIZE(deck);
            if (sz == 0) { Py_DECREF(deck); break; }
            item = PyList_GET_ITEM(deck, sz - 1);
            Py_INCREF(item);
            if (PyList_SetSlice(deck, sz - 1, sz, NULL) < 0) { Py_DECREF(item); Py_DECREF(deck); Py_DECREF(gained); return NULL; }
        } else {
            item = PyObject_CallMethod(deck, "pop", NULL);
            if (!item) { Py_DECREF(deck); Py_DECREF(gained); return NULL; }
        }
        Py_DECREF(deck);
        int rc = PyList_Append(gained, item);
        Py_DECREF(item);
        if (rc < 0) { Py_DECREF(gained); return NULL; }
    }
    Py_ssize_t gn = PyList_GET_SIZE(gained);
    if (gn > 0) {
        PyObject *hand = g(team, k_hand);
        if (!hand) { Py_DECREF(gained); return NULL; }
        int rc = list_extend_fast(hand, gained);
        Py_DECREF(hand);
        if (rc < 0) { Py_DECREF(gained); return NULL; }
        if (!silent) {
            int isp = 0;
            if (get_bool_attr(team, k_is_player, &isp) < 0) { Py_DECREF(gained); return NULL; }
            PyObject *tname = g(team, k_name);
            if (!tname) { Py_DECREF(gained); return NULL; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xF0\x9F\x8E\xB4 ") < 0 || acc_obj(&msg, tname) < 0 ||
                acc_cstr(&msg, " 摸 ") < 0 || acc_ll(&msg, (long long)gn) < 0 ||
                acc_cstr(&msg, " 张") < 0) {
                Py_XDECREF(msg); Py_DECREF(tname); Py_DECREF(gained); return NULL;
            }
            Py_DECREF(tname);
            if (isp) {
                PyObject *joined = join_card_names(gained);
                if (!joined) { Py_XDECREF(msg); Py_DECREF(gained); return NULL; }
                if (acc_cstr(&msg, "：") < 0 || acc_add(&msg, joined) < 0) {
                    Py_XDECREF(msg); Py_DECREF(gained); return NULL;
                }
            }
            if (say_and_free(game, msg) < 0) { Py_DECREF(gained); return NULL; }
        }
        PyObject *r = on_team_gain_cards_impl(game, team, gained);
        if (!r) { Py_DECREF(gained); return NULL; }
        Py_DECREF(r);
    }
    return gained;
}

static PyObject *
gm_draw_cards(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[3] = {NULL, NULL, Py_False};
    unsigned char filled[3] = {0};
    static const char *names[3] = {"team", "n", "silent"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 3) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "draw_cards() missing args"); return NULL; }
    int silent = PyObject_IsTrue(slots[2]);
    if (silent < 0) return NULL;
    return draw_cards_impl(game, slots[0], slots[1], silent);
}

/* ---- on_team_lose_cards(self, team, n) -> None ---- */
static int
on_team_lose_cards_impl(PyObject *game, PyObject *team, long long n)
{
    if (n <= 0) return 0;
    PyObject *hand = g(team, k_hand);
    if (!hand) return -1;
    PyObject *hseq = PySequence_Fast(hand, "hand");
    Py_DECREF(hand);
    if (!hseq) return -1;
    PyObject *four_n = PyLong_FromLongLong(4 * n);
    if (!four_n) { Py_DECREF(hseq); return -1; }
    Py_ssize_t hn = PySequence_Fast_GET_SIZE(hseq);
    int rc = 0;
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PySequence_Fast_GET_ITEM(hseq, i);
        int isc = energy_mode_is_charge(game, c);
        if (isc < 0) { rc = -1; goto done; }
        if (!isc) continue;
        PyObject *e = g(c, k_energy);
        if (!e) { rc = -1; goto done; }
        PyObject *add = PyNumber_Add(e, four_n);
        Py_DECREF(e);
        if (!add) { rc = -1; goto done; }
        long cap = 100;
        if (energy_cap_impl(game, c, &cap) < 0) { Py_DECREF(add); rc = -1; goto done; }
        PyObject *capobj = PyLong_FromLong(cap);
        if (!capobj) { Py_DECREF(add); rc = -1; goto done; }
        int lt = PyObject_RichCompareBool(add, capobj, Py_LT);
        if (lt < 0) { Py_DECREF(add); Py_DECREF(capobj); rc = -1; goto done; }
        PyObject *newv = lt ? add : capobj;
        if (lt) Py_DECREF(capobj); else Py_DECREF(add);
        if (PyObject_SetAttr(c, k_energy, newv) < 0) { Py_DECREF(newv); rc = -1; goto done; }
        Py_DECREF(newv);
    }
    /* for e in list(team.effects): if e.key == "HAPPY_Y" ... */
    {
        PyObject *effs = g(team, k_effects);
        if (!effs) { rc = -1; goto done; }
        PyObject *list = PySequence_List(effs);
        Py_DECREF(effs);
        if (!list) { rc = -1; goto done; }
        Py_ssize_t en = PyList_GET_SIZE(list);
        for (Py_ssize_t i = 0; i < en; i++) {
            PyObject *e = PyList_GET_ITEM(list, i);
            PyObject *ko = NULL;
            const char *k = get_utf8_attr(e, k_key, &ko);
            if (!k) { Py_DECREF(list); rc = -1; goto done; }
            int is_happy = strcmp(k, "HAPPY_Y") == 0;
            Py_DECREF(ko);
            if (!is_happy) continue;
            PyObject *st = g(e, k_source_team);
            if (!st) { Py_DECREF(list); rc = -1; goto done; }
            PyObject *src = team_by_tid_impl(game, st);
            Py_DECREF(st);
            if (!src) { Py_DECREF(list); rc = -1; goto done; }
            int sal = 0;
            if (get_bool_attr(src, k_alive, &sal) < 0) { Py_DECREF(src); Py_DECREF(list); rc = -1; goto done; }
            if (sal) {
                PyObject *dr = draw_cards_impl(game, src, m_one, 0);
                if (!dr) { Py_DECREF(src); Py_DECREF(list); rc = -1; goto done; }
                Py_DECREF(dr);
            }
            Py_DECREF(src);
        }
        Py_DECREF(list);
    }
    /* if team.has_effect("HYACINE_ULT") and team.alive: draw_cards(team, n+1, silent=False) */
    {
        int has = 0;
        PyObject *effs = g(team, k_effects);
        if (!effs) { rc = -1; goto done; }
        Py_ssize_t en = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
        for (Py_ssize_t i = 0; i < en; i++) {
            PyObject *e = PyList_GET_ITEM(effs, i);
            PyObject *ko = NULL;
            const char *k = get_utf8_attr(e, k_key, &ko);
            if (!k) { Py_DECREF(effs); rc = -1; goto done; }
            if (strcmp(k, "HYACINE_ULT") == 0) has = 1;
            Py_DECREF(ko);
            if (has) break;
        }
        Py_DECREF(effs);
        if (has) {
            int alive = 0;
            if (get_bool_attr(team, k_alive, &alive) < 0) { rc = -1; goto done; }
            if (alive) {
                PyObject *n1 = PyLong_FromLongLong(n + 1);
                if (!n1) { rc = -1; goto done; }
                PyObject *dr = draw_cards_impl(game, team, n1, 0);
                Py_DECREF(n1);
                if (!dr) { rc = -1; goto done; }
                Py_DECREF(dr);
            }
        }
    }
done:
    Py_DECREF(four_n); Py_DECREF(hseq);
    return rc;
}

static PyObject *
gm_on_team_lose_cards(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[2] = {NULL, NULL};
    unsigned char filled[2] = {0};
    static const char *names[2] = {"team", "n"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 2) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "on_team_lose_cards() missing args"); return NULL; }
    long long n = 0;
    if (obj_to_ll(slots[1], &n) < 0) return NULL;
    if (on_team_lose_cards_impl(game, slots[0], n) < 0) return NULL;
    Py_RETURN_NONE;
}

/* ---- _discard_cards(self, team, cards, to="discard") -> None ---- */
static int
discard_cards_impl(PyObject *game, PyObject *team, PyObject *cards, PyObject *to)
{
    PyObject *hand = g(team, k_hand);
    if (!hand) return -1;
    PyObject *removed = PyList_New(0);
    if (!removed) { Py_DECREF(hand); return -1; }
    PyObject *it = PyObject_GetIter(cards);
    if (!it) { Py_DECREF(removed); Py_DECREF(hand); return -1; }
    PyObject *c;
    while ((c = PyIter_Next(it)) != NULL) {
        int has = list_contains_impl(hand, c);
        if (has < 0) { Py_DECREF(c); Py_DECREF(it); Py_DECREF(removed); Py_DECREF(hand); return -1; }
        if (has) {
            if (py_list_remove(hand, c) < 0) { Py_DECREF(c); Py_DECREF(it); Py_DECREF(removed); Py_DECREF(hand); return -1; }
            int rc = PyList_Append(removed, c);
            if (rc < 0) { Py_DECREF(c); Py_DECREF(it); Py_DECREF(removed); Py_DECREF(hand); return -1; }
        }
        Py_DECREF(c);
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) { Py_DECREF(removed); Py_DECREF(hand); return -1; }
    Py_DECREF(hand);
    Py_ssize_t rn = PyList_GET_SIZE(removed);
    if (rn == 0) { Py_DECREF(removed); return 0; }
    const char *tos = NULL;
    if (to && PyUnicode_Check(to)) tos = PyUnicode_AsUTF8(to);
    if (tos && strcmp(tos, "deck_bottom") == 0) {
        PyObject *deck = g(game, k_deck);
        if (!deck) { Py_DECREF(removed); return -1; }
        if (PyList_Check(deck)) {
            int rc = PyList_SetSlice(deck, 0, 0, removed);
            Py_DECREF(deck);
            if (rc < 0) { Py_DECREF(removed); return -1; }
        } else {
            /* self.deck[:0] = removed */
            PyObject *newdeck = PyList_New(0);
            if (!newdeck) { Py_DECREF(deck); Py_DECREF(removed); return -1; }
            int rc1 = list_extend_fast(newdeck, removed);
            int rc2 = rc1 < 0 ? -1 : list_extend_fast(newdeck, deck);
            Py_DECREF(deck);
            if (rc2 < 0) { Py_DECREF(newdeck); Py_DECREF(removed); return -1; }
            if (PyObject_SetAttr(game, k_deck, newdeck) < 0) { Py_DECREF(newdeck); Py_DECREF(removed); return -1; }
            Py_DECREF(newdeck);
        }
    } else {
        PyObject *dp = g(game, k_discard_pile);
        if (!dp) { Py_DECREF(removed); return -1; }
        int rc = list_extend_fast(dp, removed);
        Py_DECREF(dp);
        if (rc < 0) { Py_DECREF(removed); return -1; }
    }
    if (on_team_lose_cards_impl(game, team, (long long)rn) < 0) { Py_DECREF(removed); return -1; }
    Py_DECREF(removed);
    return 0;
}

static PyObject *
gm__discard_cards(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[3] = {NULL, NULL, NULL}; /* team, cards, to */
    unsigned char filled[3] = {0};
    static const char *names[3] = {"team", "cards", "to"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 3) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "_discard_cards() missing args"); return NULL; }
    PyObject *to = filled[2] ? slots[2] : s2_discard;
    if (!to) { PyErr_SetString(PyExc_RuntimeError, "s2_discard not initialized"); return NULL; }
    if (discard_cards_impl(game, slots[0], slots[1], to) < 0) return NULL;
    Py_RETURN_NONE;
}

/* ---- _random_discard(self, team, count, to="discard") -> list ---- */
static PyObject *
sample_cards_sorted_desc(PyObject *game, PyObject *team, Py_ssize_t cnt, int sort_desc)
{
    PyObject *hand = g(team, k_hand);
    if (!hand) return NULL;
    Py_ssize_t hn;
    if (PyList_Check(hand)) hn = PyList_GET_SIZE(hand);
    else {
        hn = PyObject_Length(hand);
        if (hn < 0) { Py_DECREF(hand); return NULL; }
    }
    PyObject *rangeobj = PyObject_CallFunction((PyObject *)&PyRange_Type, "nn", (Py_ssize_t)0, hn);
    if (!rangeobj) { Py_DECREF(hand); return NULL; }
    PyObject *cntobj = PyLong_FromSsize_t(cnt);
    if (!cntobj) { Py_DECREF(rangeobj); Py_DECREF(hand); return NULL; }
    PyObject *rng = g(game, s_rng);
    if (!rng) { Py_DECREF(cntobj); Py_DECREF(rangeobj); Py_DECREF(hand); return NULL; }
    PyObject *sample = g(rng, s2_sample);
    Py_DECREF(rng);
    if (!sample) { Py_DECREF(cntobj); Py_DECREF(rangeobj); Py_DECREF(hand); return NULL; }
    PyObject *idxs = PyObject_CallFunctionObjArgs(sample, rangeobj, cntobj, NULL);
    Py_DECREF(sample); Py_DECREF(cntobj); Py_DECREF(rangeobj);
    if (!idxs) { Py_DECREF(hand); return NULL; }
    if (!PyList_Check(idxs)) {
        PyObject *tmp = PySequence_List(idxs);
        Py_DECREF(idxs);
        if (!tmp) { Py_DECREF(hand); return NULL; }
        idxs = tmp;
    }
    if (sort_desc) {
        if (PyList_Sort(idxs) < 0) { Py_DECREF(idxs); Py_DECREF(hand); return NULL; }
        Py_ssize_t n = PyList_GET_SIZE(idxs);
        for (Py_ssize_t i = 0; i < n / 2; i++) {
            PyObject *a = PyList_GET_ITEM(idxs, i);
            PyObject *b = PyList_GET_ITEM(idxs, n - 1 - i);
            PyList_SET_ITEM(idxs, i, b);
            PyList_SET_ITEM(idxs, n - 1 - i, a);
        }
    }
    Py_ssize_t n = PyList_GET_SIZE(idxs);
    PyObject *cards = PyList_New(n);
    if (!cards) { Py_DECREF(idxs); Py_DECREF(hand); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *io = PyList_GET_ITEM(idxs, i);
        Py_ssize_t idx = PyNumber_AsSsize_t(io, PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) { Py_DECREF(cards); Py_DECREF(idxs); Py_DECREF(hand); return NULL; }
        PyObject *item = PySequence_GetItem(hand, idx);
        if (!item) { Py_DECREF(cards); Py_DECREF(idxs); Py_DECREF(hand); return NULL; }
        PyList_SET_ITEM(cards, i, item);
    }
    Py_DECREF(idxs);
    Py_DECREF(hand);
    return cards;
}

static PyObject *
random_discard_impl(PyObject *game, PyObject *team, PyObject *count_obj, PyObject *to)
{
    long long cnt_in = 0;
    if (obj_to_ll(count_obj, &cnt_in) < 0) return NULL;
    PyObject *hand = g(team, k_hand);
    if (!hand) return NULL;
    Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : PyObject_Length(hand);
    if (hn < 0) { Py_DECREF(hand); return NULL; }
    Py_DECREF(hand);
    long long cnt = cnt_in < (long long)hn ? cnt_in : (long long)hn;
    if (cnt <= 0) return PyList_New(0);
    PyObject *cards = sample_cards_sorted_desc(game, team, (Py_ssize_t)cnt, 0);
    if (!cards) return NULL;
    if (discard_cards_impl(game, team, cards, to) < 0) { Py_DECREF(cards); return NULL; }
    return cards;
}

static PyObject *
gm__random_discard(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[3] = {NULL, NULL, NULL};
    unsigned char filled[3] = {0};
    static const char *names[3] = {"team", "count", "to"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 3) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "_random_discard() missing args"); return NULL; }
    PyObject *to = filled[2] ? slots[2] : s2_discard;
    if (!to) { PyErr_SetString(PyExc_RuntimeError, "s2_discard not initialized"); return NULL; }
    return random_discard_impl(game, slots[0], slots[1], to);
}

/* ---- _absorb_shield(self, team, amount) -> int ---- */
static int
absorb_shield_impl(PyObject *team, long long amount, long long *absorbed_out)
{
    long long absorbed = 0;
    PyObject *shields = g(team, k_shields);
    if (!shields) return -1;
    if (!PyList_Check(shields)) { Py_DECREF(shields); PyErr_SetString(PyExc_TypeError, "shields not list"); return -1; }
    while (amount > 0 && PyList_GET_SIZE(shields) > 0) {
        PyObject *sh = PyList_GET_ITEM(shields, 0);
        long long amt = 0;
        if (get_ll_attr(sh, k_amount, &amt) < 0) { Py_DECREF(shields); return -1; }
        long long take = amt < amount ? amt : amount;
        if (set_ll_attr(sh, k_amount, amt - take) < 0) { Py_DECREF(shields); return -1; }
        amount -= take;
        absorbed += take;
        if (amt - take <= 0) {
            if (PySequence_DelItem(shields, 0) < 0) { Py_DECREF(shields); return -1; }
        }
    }
    Py_DECREF(shields);
    *absorbed_out = absorbed;
    return 0;
}

static PyObject *
gm__absorb_shield(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[2] = {NULL, NULL};
    unsigned char filled[2] = {0};
    static const char *names[2] = {"team", "amount"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 2) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "_absorb_shield() missing args"); return NULL; }
    long long amount = 0;
    if (obj_to_ll(slots[1], &amount) < 0) return NULL;
    long long absorbed = 0;
    if (absorb_shield_impl(slots[0], amount, &absorbed) < 0) return NULL;
    return PyLong_FromLongLong(absorbed);
}

/* ---- damage_bonus_pct(self, src, tgt, ctx) -> int ---- */
static int
damage_bonus_pct_impl(PyObject *src, PyObject *tgt, PyObject *ctx, long long *out)
{
    /* kind */
    PyObject *kind_holder = NULL;
    const char *kind = get_utf8_attr(ctx, s_kind, &kind_holder);
    if (!kind) return -1;
    int is_basic_kind = (strcmp(kind, "basic") == 0 || strcmp(kind, "enhanced_basic") == 0);
    int is_skill_kind = (strcmp(kind, "skill") == 0 || strcmp(kind, "enhanced_skill") == 0 || strcmp(kind, "ult") == 0);
    long long pct = 0;
    int rc = 0;
    PyObject *effs = NULL;
    PyObject *seq = NULL;
    /* src.effects */
    effs = g(src, k_effects);
    if (!effs) { rc = -1; goto done; }
    seq = PySequence_Fast(effs, "effects");
    Py_DECREF(effs); effs = NULL;
    if (!seq) { rc = -1; goto done; }
    {
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *e = PySequence_Fast_GET_ITEM(seq, i);
            PyObject *kh = NULL;
            const char *k = get_utf8_attr(e, k_key, &kh);
            if (!k) { rc = -1; goto done; }
            long long d = 0;
            int need_d = 0;
            int kind_match = strcmp(k, "DMG_UP") == 0 || strcmp(k, "RM_UP") == 0 ||
                strcmp(k, "HUOHUO_UP") == 0 || strcmp(k, "LUOCHA_UP") == 0 ||
                strcmp(k, "EXTRA_TURN_UP") == 0 || strcmp(k, "HERTA_UP") == 0 ||
                strcmp(k, "SPARK") == 0 || strcmp(k, "VIBES") == 0 ||
                strcmp(k, "AFTERFLARE") == 0 ||
                (strcmp(k, "HEARTHLORN") == 0 && is_skill_kind);
            if (kind_match) need_d = 1;
            else if (strcmp(k, "AVENT_UP20") == 0) pct += 20;
            else if (strcmp(k, "AVENT_UP50") == 0) pct += 50;
            else if (strcmp(k, "AVENT_WIN") == 0) pct += 9999;
            else if (strcmp(k, "AVENT_LOSE") == 0) pct -= 6000;
            else if (strcmp(k, "BURN_FULL") == 0) pct += 50;
            else if (strcmp(k, "DUEL") == 0) pct += 50;
            if (need_d) {
                if (get_ll_attr(e, k_data, &d) < 0) { Py_DECREF(kh); rc = -1; goto done; }
                if (strcmp(k, "SPARK") == 0) pct += 10 * d;
                else if (strcmp(k, "VIBES") == 0) pct += 5 * d;
                else if (strcmp(k, "AFTERFLARE") == 0) pct += 10 * d;
                else pct += d;
            }
            Py_DECREF(kh);
        }
    }
    Py_CLEAR(seq);
    /* tgt.effects */
    effs = g(tgt, k_effects);
    if (!effs) { rc = -1; goto done; }
    seq = PySequence_Fast(effs, "effects");
    Py_DECREF(effs); effs = NULL;
    if (!seq) { rc = -1; goto done; }
    {
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *e = PySequence_Fast_GET_ITEM(seq, i);
            PyObject *kh = NULL;
            const char *k = get_utf8_attr(e, k_key, &kh);
            if (!k) { rc = -1; goto done; }
            int need_d = 0;
            if (strcmp(k, "VULN") == 0 || strcmp(k, "HYS_VULN") == 0 ||
                strcmp(k, "HAPPY_T") == 0 || strcmp(k, "FINALITY") == 0 ||
                strcmp(k, "PEARL_MARK") == 0 ||
                (strcmp(k, "BASIC_VULN") == 0 && is_basic_kind)) need_d = 1;
            if (need_d) {
                long long d = 0;
                if (get_ll_attr(e, k_data, &d) < 0) { Py_DECREF(kh); rc = -1; goto done; }
                if (strcmp(k, "HAPPY_T") == 0) pct += 10 * d;
                else pct += d;
            }
            Py_DECREF(kh);
        }
    }
    Py_CLEAR(seq);
    if (is_basic_kind) {
        PyObject *s = th_effect_sum(src, &s2_BASIC_UP, 1);
        if (!s) { rc = -1; goto done; }
        long long sv = 0;
        if (obj_to_ll(s, &sv) < 0) { Py_DECREF(s); rc = -1; goto done; }
        Py_DECREF(s);
        long long eb = 0;
        if (get_ll_attr(ctx, s2_extra_bonus, &eb) < 0) { rc = -1; goto done; }
        pct += sv + eb;
    }
    *out = pct;
done:
    Py_XDECREF(seq);
    Py_XDECREF(effs);
    Py_XDECREF(kind_holder);
    return rc;
}

static PyObject *
gm_damage_bonus_pct(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[3] = {NULL, NULL, NULL};
    unsigned char filled[3] = {0};
    static const char *names[3] = {"src", "tgt", "ctx"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 3) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2]) { PyErr_SetString(PyExc_TypeError, "damage_bonus_pct() missing args"); return NULL; }
    long long pct = 0;
    if (damage_bonus_pct_impl(slots[0], slots[1], slots[2], &pct) < 0) return NULL;
    return PyLong_FromLongLong(pct);
}

/* _scale_digits 的 C 版 */
static void
scale_digits_c(long long m, long long n, long long k, long long new_total,
               long long *om, long long *on, long long *ok)
{
    long long total = m + n + k;
    if (total <= 0) { *om = 0; *on = new_total; *ok = 0; return; }
    if (new_total == total) { *om = m; *on = n; *ok = k; return; }
    double ratio = (double)new_total / (double)total;
    long long vals[3];
    vals[0] = (long long)floor((double)m * ratio);
    vals[1] = (long long)floor((double)n * ratio);
    vals[2] = (long long)floor((double)k * ratio);
    long long rem = new_total - (vals[0] + vals[1] + vals[2]);
    long long orig[3] = {m, n, k};
    int order[3], no = 0;
    for (int i = 0; i < 3; i++) if (orig[i] > 0) order[no++] = i;
    if (no == 0) { order[0] = 0; no = 1; }
    int i = 0;
    while (rem > 0) { vals[order[i % no]] += 1; rem -= 1; i++; }
    while (rem < 0) {
        for (int j = 0; j < no && rem < 0; j++) {
            int idx = order[j];
            if (vals[idx] > 0) { vals[idx] -= 1; rem += 1; }
        }
    }
    *om = vals[0]; *on = vals[1]; *ok = vals[2];
}

/* ---- apply_packet(self, ctx, tgt, m, n, k, pierce=False) -> int ---- */
static PyObject *
apply_packet_impl(PyObject *game, PyObject *ctx, PyObject *tgt,
                  PyObject *m_obj, PyObject *n_obj, PyObject *k_obj, int pierce)
{
    PyObject *src = NULL, *caster = NULL;
    PyObject *kind_holder = NULL, *src_player_holder = NULL;
    PyObject *removed_cards = NULL, *hand = NULL, *cards = NULL, *idxs = NULL;
    PyObject *msg = NULL, *bound = NULL, *tmp = NULL, *prompt = NULL;
    PyObject *tname = NULL, *sname = NULL;
    int alive = 0, over = 0;
    if (get_bool_attr(tgt, k_alive, &alive) < 0) goto fail;
    if (get_bool_attr(game, s_game_over, &over) < 0) goto fail;
    if (!alive || over) return PyLong_FromLong(0);
    src = g(ctx, s_team_a);
    if (!src) goto fail;
    caster = g(ctx, s_caster_a);
    if (!caster) goto fail;
    const char *kind = get_utf8_attr(ctx, s_kind, &kind_holder);
    if (!kind) goto fail;
    int is_basic = (strcmp(kind, "basic") == 0 || strcmp(kind, "enhanced_basic") == 0);
    int is_skill = (strcmp(kind, "skill") == 0 || strcmp(kind, "enhanced_skill") == 0);
    int modified = is_basic || is_skill || strcmp(kind, "ult") == 0 || strcmp(kind, "auto") == 0;
    long long mi = 0, ni = 0, ki = 0;
    if (obj_to_ll(m_obj, &mi) < 0) goto fail;
    if (obj_to_ll(n_obj, &ni) < 0) goto fail;
    if (obj_to_ll(k_obj, &ki) < 0) goto fail;
    long long heals[3] = {mi < 0 ? -mi : 0, ni < 0 ? -ni : 0, ki < 0 ? -ki : 0};
    long long m = mi > 0 ? mi : 0;
    long long n = ni > 0 ? ni : 0;
    long long k = ki > 0 ? ki : 0;
    long long base_total = m + n + k;
    if (base_total <= 0) {
        for (int i = 0; i < 3; i++) {
            long long h = heals[i];
            if (h <= 0) continue;
            tmp = PyLong_FromLongLong(h);
            if (!tmp) goto fail;
            PyObject *gained = draw_cards_impl(game, tgt, tmp, 0);
            Py_DECREF(tmp); tmp = NULL;
            if (!gained) goto fail;
            Py_DECREF(gained);
            tname = g(tgt, k_name);
            if (!tname) goto fail;
            if (acc_cstr(&msg, "  \xE2\x9C\x9A ") < 0 || acc_obj(&msg, tname) < 0 ||
                acc_cstr(&msg, " 被补回 ") < 0 || acc_ll(&msg, h) < 0 ||
                acc_cstr(&msg, " 张牌") < 0) goto fail;
            Py_CLEAR(tname);
            if (say_and_free(game, msg) < 0) { msg = NULL; goto fail; }
            msg = NULL;
        }
        goto ret_zero;
    }
    if (modified) {
        long long pct = 0;
        if (damage_bonus_pct_impl(src, tgt, ctx, &pct) < 0) goto fail;
        double mult = 1.0 + (double)pct / 100.0;
        if (mult < 0.0) mult = 0.0;
        long long flat = 0;
        if (is_basic) {
            PyObject *s = th_effect_sum(src, &s2_BASIC_FLAT, 1);
            if (!s) goto fail;
            if (obj_to_ll(s, &flat) < 0) { Py_DECREF(s); goto fail; }
            Py_DECREF(s);
        }
        long long new_total = (long long)floor((double)base_total * mult + 1e-9) + flat;
        scale_digits_c(m, n, k, new_total, &m, &n, &k);
        if (base_total && flat && is_basic && m + n + k == 0) n = flat;
    }
    {
        PyObject *sw = th_effect_sum(tgt, &s2_SW_AMP, 1);
        if (!sw) goto fail;
        long long swv = 0;
        if (obj_to_ll(sw, &swv) < 0) { Py_DECREF(sw); goto fail; }
        Py_DECREF(sw);
        if (swv) { m += swv; n += swv; k += swv; }
    }
    long long new_total = m + n + k;
    if (new_total <= 0) goto ret_zero;
    {
        PyObject *mech = g(game, s_season_mechanic);
        if (!mech) goto fail;
        int is_gamble = (mech == s_du_ming) ? 1 : PyObject_RichCompareBool(mech, s_du_ming, Py_EQ);
        Py_DECREF(mech);
        if (is_gamble < 0) goto fail;
        if (is_gamble) {
            bound = PyObject_GetAttrString(game, "_gamble_times");
            if (!bound) goto fail;
            PyObject *tr = PyObject_CallFunctionObjArgs(bound, src, NULL);
            Py_CLEAR(bound);
            if (!tr) goto fail;
            long long times = 0;
            if (obj_to_ll(tr, &times) < 0) { Py_DECREF(tr); goto fail; }
            Py_DECREF(tr);
            if (times <= 0) goto ret_zero;
            if (times > 1) { m *= times; n *= times; k *= times; new_total = m + n + k; }
        }
    }
    long long absorbed = 0;
    if (!pierce) {
        if (absorb_shield_impl(tgt, new_total, &absorbed) < 0) goto fail;
        long long rem = new_total - absorbed;
        if (absorbed) scale_digits_c(m, n, k, rem, &m, &n, &k);
    }
    removed_cards = PyList_New(0);
    if (!removed_cards) goto fail;
    for (int i = 0; i < 3; i++) {
        long long h = heals[i];
        if (h <= 0) continue;
        tmp = PyLong_FromLongLong(h);
        if (!tmp) goto fail;
        PyObject *gained = draw_cards_impl(game, tgt, tmp, 0);
        Py_DECREF(tmp); tmp = NULL;
        if (!gained) goto fail;
        Py_DECREF(gained);
        tname = g(tgt, k_name);
        if (!tname) goto fail;
        if (acc_cstr(&msg, "  \xE2\x9C\x9A ") < 0 || acc_obj(&msg, tname) < 0 ||
            acc_cstr(&msg, " 被补回 ") < 0 || acc_ll(&msg, h) < 0 ||
            acc_cstr(&msg, " 张牌") < 0) goto fail;
        Py_CLEAR(tname);
        if (say_and_free(game, msg) < 0) { msg = NULL; goto fail; }
        msg = NULL;
    }
    /* m：系统随机弃 */
    hand = g(tgt, k_hand);
    if (!hand) goto fail;
    {
        Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : PyObject_Length(hand);
        if (hn < 0) goto fail;
        long long cnt = m < (long long)hn ? m : (long long)hn;
        if (cnt > 0) {
            cards = sample_cards_sorted_desc(game, tgt, (Py_ssize_t)cnt, 1);
            if (!cards) goto fail;
            if (discard_cards_impl(game, tgt, cards, s2_discard) < 0) goto fail;
            if (list_extend_fast(removed_cards, cards) < 0) goto fail;
            Py_CLEAR(cards);
        }
    }
    /* n：目标自选弃 */
    {
        Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : PyObject_Length(hand);
        if (hn < 0) goto fail;
        long long cnt = n < (long long)hn ? n : (long long)hn;
        if (cnt > 0) {
            tname = g(tgt, k_name);
            if (!tname) goto fail;
            if (acc_obj(&prompt, tname) < 0 || acc_cstr(&prompt, " 自选 ") < 0 ||
                acc_ll(&prompt, cnt) < 0 || acc_cstr(&prompt, " 张弃掉") < 0) goto fail;
            bound = PyObject_GetAttrString(game, "_choose_from_hand");
            if (!bound) goto fail;
            tmp = PyLong_FromLongLong(cnt);
            if (!tmp) goto fail;
            PyObject *chosen = PyObject_CallFunctionObjArgs(bound, tgt, tmp, Py_True, prompt, NULL);
            Py_DECREF(tmp); tmp = NULL;
            Py_CLEAR(bound);
            Py_CLEAR(prompt);
            Py_CLEAR(tname);
            if (!chosen) goto fail;
            cards = chosen;
            if (discard_cards_impl(game, tgt, cards, s2_discard) < 0) goto fail;
            if (list_extend_fast(removed_cards, cards) < 0) goto fail;
            Py_CLEAR(cards);
        }
    }
    /* k：施放者盲选拿过来 */
    {
        Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : PyObject_Length(hand);
        if (hn < 0) goto fail;
        long long cnt = k < (long long)hn ? k : (long long)hn;
        if (cnt > 0) {
            int sp_flag = 0;
            if (get_bool_attr(src, k_is_player, &sp_flag) < 0) goto fail;
            if (sp_flag) {
                PyObject *labels = PyList_New(0);
                if (!labels) goto fail;
                for (Py_ssize_t i = 0; i < hn; i++) {
                    PyObject *lab = NULL;
                    if (acc_cstr(&lab, "第") < 0 || acc_ll(&lab, (long long)(i + 1)) < 0 ||
                        acc_cstr(&lab, "张(盲选)") < 0) {
                        Py_XDECREF(lab); Py_DECREF(labels); goto fail;
                    }
                    int rc = PyList_Append(labels, lab);
                    Py_DECREF(lab);
                    if (rc < 0) { Py_DECREF(labels); goto fail; }
                }
                tname = g(tgt, k_name);
                if (!tname) { Py_DECREF(labels); goto fail; }
                if (acc_cstr(&prompt, "从 ") < 0 || acc_obj(&prompt, tname) < 0 ||
                    acc_cstr(&prompt, " 盲选 ") < 0 || acc_ll(&prompt, cnt) < 0 ||
                    acc_cstr(&prompt, " 张加入手牌") < 0) {
                    Py_DECREF(labels); goto fail;
                }
                Py_CLEAR(tname);
                PyObject *ui = g(game, s_ui);
                if (!ui) { Py_DECREF(labels); goto fail; }
                PyObject *ask = g(ui, s2_ask_cards);
                Py_DECREF(ui);
                if (!ask) { Py_DECREF(labels); goto fail; }
                tmp = PyLong_FromLongLong(cnt);
                if (!tmp) { Py_DECREF(labels); Py_DECREF(ask); goto fail; }
                PyObject *callargs = PyTuple_Pack(2, labels, tmp);
                Py_DECREF(labels); Py_DECREF(tmp); tmp = NULL;
                if (!callargs) { Py_DECREF(ask); goto fail; }
                PyObject *kwargs = PyDict_New();
                if (!kwargs) { Py_DECREF(callargs); Py_DECREF(ask); goto fail; }
                if (PyDict_SetItem(kwargs, s2_prompt, prompt) < 0) {
                    Py_DECREF(kwargs); Py_DECREF(callargs); Py_DECREF(ask); goto fail;
                }
                PyObject *idxs_raw = PyObject_Call(ask, callargs, kwargs);
                Py_DECREF(kwargs); Py_DECREF(callargs); Py_DECREF(ask);
                if (!idxs_raw) goto fail;
                PyObject *valid = PyList_New(0);
                if (!valid) { Py_DECREF(idxs_raw); goto fail; }
                PyObject *seq = PySequence_Fast(idxs_raw, "ask_cards");
                Py_DECREF(idxs_raw);
                if (!seq) { Py_DECREF(valid); goto fail; }
                PyObject *lenobj = PyLong_FromSsize_t(hn);
                if (!lenobj) { Py_DECREF(seq); Py_DECREF(valid); goto fail; }
                Py_ssize_t ni2 = PySequence_Fast_GET_SIZE(seq);
                for (Py_ssize_t i = 0; i < ni2; i++) {
                    PyObject *o = PySequence_Fast_GET_ITEM(seq, i);
                    int g1 = PyObject_RichCompareBool(m_zero, o, Py_LE);
                    if (g1 < 0) { Py_DECREF(lenobj); Py_DECREF(seq); Py_DECREF(valid); goto fail; }
                    if (!g1) continue;
                    int g2 = PyObject_RichCompareBool(o, lenobj, Py_LT);
                    if (g2 < 0) { Py_DECREF(lenobj); Py_DECREF(seq); Py_DECREF(valid); goto fail; }
                    if (!g2) continue;
                    if (PyList_Append(valid, o) < 0) { Py_DECREF(lenobj); Py_DECREF(seq); Py_DECREF(valid); goto fail; }
                }
                Py_DECREF(lenobj); Py_DECREF(seq);
                /* cards = [hand[i] for i in valid][:cnt] */
                PyObject *allcards = PyList_New(0);
                if (!allcards) { Py_DECREF(valid); goto fail; }
                Py_ssize_t vn = PyList_GET_SIZE(valid);
                for (Py_ssize_t i = 0; i < vn; i++) {
                    PyObject *io = PyList_GET_ITEM(valid, i);
                    Py_ssize_t idx = PyNumber_AsSsize_t(io, PyExc_IndexError);
                    if (idx == -1 && PyErr_Occurred()) { Py_DECREF(allcards); Py_DECREF(valid); goto fail; }
                    PyObject *it = PySequence_GetItem(hand, idx);
                    if (!it) { Py_DECREF(allcards); Py_DECREF(valid); goto fail; }
                    int rc = PyList_Append(allcards, it);
                    Py_DECREF(it);
                    if (rc < 0) { Py_DECREF(allcards); Py_DECREF(valid); goto fail; }
                }
                Py_DECREF(valid);
                cards = PyList_GetSlice(allcards, 0, (Py_ssize_t)cnt);
                Py_DECREF(allcards);
                if (!cards) goto fail;
            } else {
                cards = sample_cards_sorted_desc(game, tgt, (Py_ssize_t)cnt, 1);
                if (!cards) goto fail;
            }
            Py_CLEAR(idxs);
            /* stolen */
            PyObject *stolen = PyList_New(0);
            if (!stolen) goto fail;
            Py_ssize_t cn = PyList_GET_SIZE(cards);
            for (Py_ssize_t i = 0; i < cn; i++) {
                PyObject *c = PyList_GET_ITEM(cards, i);
                int has = list_contains_impl(hand, c);
                if (has < 0) { Py_DECREF(stolen); goto fail; }
                if (has) {
                    if (py_list_remove(hand, c) < 0) { Py_DECREF(stolen); goto fail; }
                    if (PyList_Append(stolen, c) < 0) { Py_DECREF(stolen); goto fail; }
                }
            }
            Py_ssize_t sn = PyList_GET_SIZE(stolen);
            if (sn > 0) {
                if (on_team_lose_cards_impl(game, tgt, (long long)sn) < 0) { Py_DECREF(stolen); goto fail; }
                PyObject *shand = g(src, k_hand);
                if (!shand) { Py_DECREF(stolen); goto fail; }
                int rc = list_extend_fast(shand, stolen);
                Py_DECREF(shand);
                if (rc < 0) { Py_DECREF(stolen); goto fail; }
                PyObject *stt = g(src, k_stolen_this_turn);
                if (!stt) { Py_DECREF(stolen); goto fail; }
                PyObject *tid = g(tgt, k_tid);
                if (!tid) { Py_DECREF(stt); Py_DECREF(stolen); goto fail; }
                tmp = PyLong_FromSsize_t(sn);
                if (!tmp) { Py_DECREF(tid); Py_DECREF(stt); Py_DECREF(stolen); goto fail; }
                PyObject *pair = PyTuple_Pack(2, tid, tmp);
                Py_DECREF(tid); Py_DECREF(tmp); tmp = NULL;
                if (!pair) { Py_DECREF(stt); Py_DECREF(stolen); goto fail; }
                int arc = PyList_Append(stt, pair);
                Py_DECREF(pair); Py_DECREF(stt);
                if (arc < 0) { Py_DECREF(stolen); goto fail; }
                PyObject *gr = on_team_gain_cards_impl(game, src, stolen);
                if (!gr) { Py_DECREF(stolen); goto fail; }
                Py_DECREF(gr);
                if (list_extend_fast(removed_cards, stolen) < 0) { Py_DECREF(stolen); goto fail; }
                int sp2 = 0;
                if (get_bool_attr(src, k_is_player, &sp2) < 0) { Py_DECREF(stolen); goto fail; }
                sname = g(src, k_name);
                if (!sname) { Py_DECREF(stolen); goto fail; }
                tname = g(tgt, k_name);
                if (!tname) { Py_DECREF(stolen); goto fail; }
                if (sp2) {
                    PyObject *joined = join_card_names(stolen);
                    if (!joined) { Py_DECREF(stolen); goto fail; }
                    if (acc_cstr(&msg, "  \xF0\x9F\xAB\xB3 你从 ") < 0 || acc_obj(&msg, tname) < 0 ||
                        acc_cstr(&msg, " 拿到：") < 0 || acc_add(&msg, joined) < 0) {
                        Py_DECREF(stolen); goto fail;
                    }
                } else {
                    if (acc_cstr(&msg, "  \xF0\x9F\xAB\xB3 ") < 0 || acc_obj(&msg, sname) < 0 ||
                        acc_cstr(&msg, " 从 ") < 0 || acc_obj(&msg, tname) < 0 ||
                        acc_cstr(&msg, " 拿走 ") < 0 || acc_ll(&msg, (long long)sn) < 0 ||
                        acc_cstr(&msg, " 张牌") < 0) {
                        Py_DECREF(stolen); goto fail;
                    }
                }
                Py_CLEAR(sname); Py_CLEAR(tname);
                if (say_and_free(game, msg) < 0) { msg = NULL; Py_DECREF(stolen); goto fail; }
                msg = NULL;
            }
            Py_DECREF(stolen);
            Py_CLEAR(cards);
        }
    }
    long long actual = absorbed + (long long)PyList_GET_SIZE(removed_cards);
    if (modified && actual > 0) {
        PyObject *td = g(src, k_turn_damage);
        if (!td) goto fail;
        tmp = PyLong_FromLongLong(actual);
        if (!tmp) { Py_DECREF(td); goto fail; }
        PyObject *ntd = PyNumber_Add(td, tmp);
        Py_DECREF(td); Py_DECREF(tmp); tmp = NULL;
        if (!ntd) goto fail;
        if (PyObject_SetAttr(src, k_turn_damage, ntd) < 0) { Py_DECREF(ntd); goto fail; }
        Py_DECREF(ntd);
    }
    {
        PyObject *spark = th_effect_sum(src, &s2_SPARK, 1);
        if (!spark) goto fail;
        long long spv = 0;
        if (obj_to_ll(spark, &spv) < 0) { Py_DECREF(spark); goto fail; }
        Py_DECREF(spark);
        int sal = 0;
        if (spv > 0 && actual > 0) {
            if (get_bool_attr(src, k_alive, &sal) < 0) goto fail;
        }
        if (spv > 0 && actual > 0 && sal) {
            long long self_hurt = (actual * spv) / 50;
            if (self_hurt > 0) {
                sname = g(src, k_name);
                if (!sname) goto fail;
                if (acc_cstr(&msg, "  \xF0\x9F\x94\xA5 火种反噬：") < 0 || acc_obj(&msg, sname) < 0 ||
                    acc_cstr(&msg, " 自损 ") < 0 || acc_ll(&msg, self_hurt) < 0 ||
                    acc_cstr(&msg, " 张") < 0) goto fail;
                Py_CLEAR(sname);
                if (say_and_free(game, msg) < 0) { msg = NULL; goto fail; }
                msg = NULL;
                tmp = PyLong_FromLongLong(self_hurt);
                if (!tmp) goto fail;
                PyObject *rd = random_discard_impl(game, src, tmp, s2_discard);
                Py_DECREF(tmp); tmp = NULL;
                if (!rd) goto fail;
                Py_DECREF(rd);
            }
        }
    }
    sname = g(src, k_name);
    if (!sname) goto fail;
    tname = g(tgt, k_name);
    if (!tname) goto fail;
    if (acc_cstr(&msg, "  \xE2\x9A\x94 ") < 0 || acc_obj(&msg, sname) < 0 ||
        acc_cstr(&msg, "\xE2\x86\x92") < 0 || acc_obj(&msg, tname) < 0 ||
        acc_cstr(&msg, " 损牌 (护盾吸收") < 0 || acc_ll(&msg, absorbed) < 0 ||
        acc_cstr(&msg, "\xEF\xBC\x8C实际") < 0 || acc_ll(&msg, actual) < 0 ||
        acc_cstr(&msg, ")") < 0) goto fail;
    Py_CLEAR(sname); Py_CLEAR(tname);
    if (say_and_free(game, msg) < 0) { msg = NULL; goto fail; }
    msg = NULL;
    {
        PyObject *thand = g(tgt, k_hand);
        if (!thand) goto fail;
        int htruth = PyObject_IsTrue(thand);
        Py_DECREF(thand);
        if (htruth < 0) goto fail;
        if (!htruth) {
            bound = PyObject_GetAttrString(game, "_handle_death");
            if (!bound) goto fail;
            PyObject *dr = PyObject_CallFunctionObjArgs(bound, tgt, src, caster, removed_cards, NULL);
            Py_CLEAR(bound);
            if (!dr) goto fail;
            Py_DECREF(dr);
        }
    }
    Py_XDECREF(src); Py_XDECREF(caster); Py_XDECREF(kind_holder);
    Py_XDECREF(removed_cards); Py_XDECREF(hand); Py_XDECREF(cards); Py_XDECREF(idxs);
    Py_XDECREF(msg); Py_XDECREF(bound); Py_XDECREF(tmp); Py_XDECREF(prompt);
    Py_XDECREF(tname); Py_XDECREF(sname);
    return PyLong_FromLongLong(actual);
ret_zero:
    Py_XDECREF(src); Py_XDECREF(caster); Py_XDECREF(kind_holder);
    Py_XDECREF(removed_cards); Py_XDECREF(hand); Py_XDECREF(cards); Py_XDECREF(idxs);
    Py_XDECREF(msg); Py_XDECREF(bound); Py_XDECREF(tmp); Py_XDECREF(prompt);
    Py_XDECREF(tname); Py_XDECREF(sname);
    return PyLong_FromLong(0);
fail:
    Py_XDECREF(src); Py_XDECREF(caster); Py_XDECREF(kind_holder);
    Py_XDECREF(removed_cards); Py_XDECREF(hand); Py_XDECREF(cards); Py_XDECREF(idxs);
    Py_XDECREF(msg); Py_XDECREF(bound); Py_XDECREF(tmp); Py_XDECREF(prompt);
    Py_XDECREF(tname); Py_XDECREF(sname);
    return NULL;
}

static PyObject *
gm_apply_packet(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[6] = {NULL, NULL, NULL, NULL, NULL, Py_False};
    unsigned char filled[6] = {0};
    static const char *names[6] = {"ctx", "tgt", "m", "n", "k", "pierce"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 6) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2] || !filled[3] || !filled[4]) {
        PyErr_SetString(PyExc_TypeError, "apply_packet() missing args");
        return NULL;
    }
    int pierce = PyObject_IsTrue(slots[5]);
    if (pierce < 0) return NULL;
    return apply_packet_impl(game, slots[0], slots[1], slots[2], slots[3], slots[4], pierce);
}

/* gm_on_team_gain_cards 的 fastcall 包装（主体为前面的 on_team_gain_cards_impl） */
static PyObject *
gm_on_team_gain_cards(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[2] = {NULL, NULL}; unsigned char filled[2] = {0};
    static const char *names[2] = {"team", "cards"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 2) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "on_team_gain_cards() missing args"); return NULL; }
    return on_team_gain_cards_impl(game, slots[0], slots[1]);
}

static PyObject *
gm_apply_aura(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[2] = {NULL, NULL};
    unsigned char filled[2] = {0};
    static const char *names[2] = {"team", "card"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 2) < 0) return NULL;
    if (!filled[0] || !filled[1]) { PyErr_SetString(PyExc_TypeError, "apply_aura() missing args"); return NULL; }
    return apply_aura_impl(game, slots[0], slots[1]);
}

/* =====================================================================
 * 第十部分：add_effect / hit_check C 化，并让 cx_eff_crt / cx_atk 直调
 * ===================================================================== */
static PyObject *s2_id, *s2_instant, *s2_stack, *s2_stack_max, *s2_refresh, *s2_av_start,
    *s2_HIT_UP, *s2_RES_UP, *s2_randrange, *s2_debuff, *s2_kafka_immune, *s2_effect_by_key_m,
    *s2_neg_one, *s2_kafka, *s2_base_prob;

static int
list_append_any(PyObject *lst, PyObject *item)
{
    if (PyList_Check(lst)) return PyList_Append(lst, item);
    PyObject *r = PyObject_CallMethod(lst, "append", "O", item);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

static PyObject *
make_effect(PyObject *eid_obj, PyObject *key, PyObject *data, PyObject *duration,
            PyObject *source_uid, PyObject *source_team, PyObject *av_left)
{
    if (!Effect_t) { PyErr_SetString(PyExc_RuntimeError, "Effect type not set"); return NULL; }
    PyObject *e = new_inst(Effect_t);
    if (!e) return NULL;
    PyObject *d = inst_dict(e);
    if (!d) { Py_DECREF(e); return NULL; }
    PyObject *extra = PyDict_New();
    if (!extra) { Py_DECREF(d); Py_DECREF(e); return NULL; }
    int bad = 0;
    bad |= PyDict_SetItem(d, k_eid, eid_obj);
    bad |= PyDict_SetItem(d, k_key, key);
    bad |= PyDict_SetItem(d, k_data, data);
    bad |= PyDict_SetItem(d, k_duration, duration);
    bad |= PyDict_SetItem(d, k_source_uid, source_uid);
    bad |= PyDict_SetItem(d, k_source_team, source_team);
    bad |= PyDict_SetItem(d, k_av_left, av_left);
    bad |= PyDict_SetItem(d, k_extra, extra);
    Py_DECREF(extra); Py_DECREF(d);
    if (bad) { Py_DECREF(e); return NULL; }
    return e;
}

static PyObject *
fc_set_effect_type(PyObject *self, PyObject *args)
{
    PyObject *t;
    if (!PyArg_ParseTuple(args, "O", &t)) return NULL;
    Py_XSETREF(Effect_t, Py_NewRef(t));
    Py_RETURN_NONE;
}

static PyObject *
add_effect_impl(PyObject *game, PyObject *team, PyObject *key, PyObject *data,
                PyObject *duration, PyObject *source_uid, PyObject *source_team)
{
    PyObject *assets = g(game, s_assets_k);
    if (!assets) return NULL;
    PyObject *ebk = g(assets, s2_effect_by_key_m);
    Py_DECREF(assets);
    if (!ebk) return NULL;
    if (!PyDict_Check(ebk)) { Py_DECREF(ebk); PyErr_SetString(PyExc_TypeError, "effect_by_key not dict"); return NULL; }
    PyObject *meta = PyDict_GetItemWithError(ebk, key);
    if (!meta) {
        if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, key);
        Py_DECREF(ebk);
        return NULL;
    }
    Py_INCREF(meta);
    Py_DECREF(ebk);
    if (!PyDict_Check(meta)) {
        PyObject *idv = PyObject_GetItem(meta, s2_id);
        if (!idv) { Py_DECREF(meta); return NULL; }
        Py_DECREF(meta);
        Py_DECREF(idv);
        PyErr_SetString(PyExc_TypeError, "effect meta not dict");
        return NULL;
    }
    PyObject *idv = PyDict_GetItemWithError(meta, s2_id);
    if (!idv) {
        if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, s2_id);
        Py_DECREF(meta);
        return NULL;
    }
    PyObject *eid_obj = PyNumber_Long(idv);
    if (!eid_obj) { Py_DECREF(meta); return NULL; }

    /* if team is None or not team.alive: return None */
    if (team == Py_None) { Py_DECREF(eid_obj); Py_DECREF(meta); Py_RETURN_NONE; }
    int alive = 0;
    if (get_bool_attr(team, k_alive, &alive) < 0) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    if (!alive) { Py_DECREF(eid_obj); Py_DECREF(meta); Py_RETURN_NONE; }

    if (!PyUnicode_Check(key)) { PyErr_SetString(PyExc_TypeError, "effect key must be str"); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    const char *ks2 = PyUnicode_AsUTF8(key);
    if (!ks2) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    if (strcmp(ks2, "SHIELD") == 0) { Py_DECREF(eid_obj); Py_DECREF(meta); Py_RETURN_NONE; }
    PyObject *instv = PyDict_GetItemWithError(meta, s2_instant);
    if (!instv && PyErr_Occurred()) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    if (instv) {
        int t = PyObject_IsTrue(instv);
        if (t < 0) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        if (t) { Py_DECREF(eid_obj); Py_DECREF(meta); Py_RETURN_NONE; }
    }
    if (strcmp(ks2, "EXTRA_BASIC") == 0) {
        PyObject *bound = PyObject_GetAttrString(game, "_card_by_uid");
        if (!bound) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        PyObject *card = PyObject_CallFunctionObjArgs(bound, team, source_uid, NULL);
        Py_DECREF(bound);
        if (!card) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        if (card != Py_None) {
            long long eb = 0;
            if (get_ll_attr(card, k_extra_basic, &eb) < 0) { Py_DECREF(card); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            if (set_ll_attr(card, k_extra_basic, eb + 1) < 0) { Py_DECREF(card); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            if (PyObject_SetAttr(card, k_extra_basic_bonus, data) < 0) { Py_DECREF(card); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            PyObject *nm = g(card, k_name);
            if (!nm) { Py_DECREF(card); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xE2\x9C\xA8 ") < 0 || acc_obj(&msg, nm) < 0 ||
                acc_cstr(&msg, " 获得一次额外普攻（增伤 ") < 0 || acc_obj(&msg, data) < 0 ||
                acc_cstr(&msg, "%）") < 0) {
                Py_XDECREF(msg); Py_DECREF(nm); Py_DECREF(card); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL;
            }
            Py_DECREF(nm); Py_DECREF(card);
            if (say_and_free(game, msg) < 0) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        } else {
            Py_DECREF(card);
        }
        Py_DECREF(eid_obj); Py_DECREF(meta); Py_RETURN_NONE;
    }
    if (strcmp(ks2, "DUEL") == 0) {
        PyObject *src = team_by_tid_impl(game, source_team);
        if (!src) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        int ok = 0;
        if (src != Py_None) {
            int sa = 0;
            if (get_bool_attr(src, k_alive, &sa) < 0) { Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            if (sa) {
                int ta = 0;
                if (get_bool_attr(team, k_alive, &ta) < 0) { Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
                if (ta) ok = 1;
            }
        }
        if (ok) {
            PyObject *tid = g(team, k_tid);
            if (!tid) { Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            PyObject *duel = PyDict_New();
            if (!duel) { Py_DECREF(tid); Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            int bad = PyDict_SetItem(duel, s_duel_a, source_team) < 0 ||
                      PyDict_SetItem(duel, s_duel_b, tid) < 0 ||
                      PyObject_SetAttr(game, k_duel, duel) < 0;
            Py_DECREF(duel); Py_DECREF(tid);
            if (bad) { Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            PyObject *sn = g(src, k_name);
            PyObject *tn = g(team, k_name);
            if (!sn || !tn) { Py_XDECREF(sn); Py_XDECREF(tn); Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xE2\x9A\x94 ") < 0 || acc_obj(&msg, sn) < 0 ||
                acc_cstr(&msg, " 与 ") < 0 || acc_obj(&msg, tn) < 0 ||
                acc_cstr(&msg, " 进入绝命对峙！") < 0) {
                Py_XDECREF(msg); Py_DECREF(sn); Py_DECREF(tn); Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL;
            }
            Py_DECREF(sn); Py_DECREF(tn);
            if (say_and_free(game, msg) < 0) { Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            for (int rep = 0; rep < 2; rep++) {
                PyObject *tm = rep == 0 ? src : team;
                PyObject *eff = make_effect(eid_obj, key, m_zero, m_zero, source_uid, source_team, Py_None);
                if (!eff) { Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
                PyObject *effs = g(tm, k_effects);
                if (!effs) { Py_DECREF(eff); Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
                int rc = list_append_any(effs, eff);
                Py_DECREF(effs); Py_DECREF(eff);
                if (rc < 0) { Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            }
        }
        Py_DECREF(src); Py_DECREF(eid_obj); Py_DECREF(meta); Py_RETURN_NONE;
    }
    /* existing = [e for e in team.effects if e.key == key] */
    PyObject *effs = g(team, k_effects);
    if (!effs) { Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    PyObject *existing = PyList_New(0);
    if (!existing) { Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    Py_ssize_t en = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < en; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *ek = g(e, k_key);
        if (!ek) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        int eq = (ek == key) ? 1 : PyObject_RichCompareBool(ek, key, Py_EQ);
        Py_DECREF(ek);
        if (eq < 0) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        if (eq) {
            if (PyList_Append(existing, e) < 0) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        }
    }
    /* stack_mode = meta.get("stack", "stack") */
    const char *smode = "stack";
    PyObject *smv = PyDict_GetItemWithError(meta, s2_stack);
    if (!smv && PyErr_Occurred()) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    if (smv) {
        const char *s = PyUnicode_AsUTF8(smv);
        if (!s) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        smode = s;
    }
    /* stack_max = int(meta.get("stack_max", 0) or 0) */
    long long stack_max = 0;
    PyObject *smx = PyDict_GetItemWithError(meta, s2_stack_max);
    if (!smx && PyErr_Occurred()) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    if (smx) {
        int tr = PyObject_IsTrue(smx);
        if (tr < 0) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        if (tr) {
            if (obj_to_ll(smx, &stack_max) < 0) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        }
    }
    /* av_left */
    PyObject *dur_new = NULL;
    PyObject *av_left = Py_NewRef(Py_None);
    PyObject *avv = PyDict_GetItemWithError(meta, k_av);
    if (!avv && PyErr_Occurred()) { Py_DECREF(av_left); Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
    if (avv) {
        int tr = PyObject_IsTrue(avv);
        if (tr < 0) { Py_DECREF(av_left); Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        if (tr) {
            PyObject *asv = PyDict_GetItemWithError(meta, s2_av_start);
            if (!asv && PyErr_Occurred()) { Py_DECREF(av_left); Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            PyObject *srcval = asv;
            PyObject *tmpf = NULL;
            if (!asv) {
                double d = strcmp(ks2, "BURN_FULL") == 0 ? 256.0 :
                           (strcmp(ks2, "LIAOLUAN") == 0 ? 240.0 : 999.0);
                tmpf = PyFloat_FromDouble(d);
                srcval = tmpf;
            }
            Py_DECREF(av_left);
            av_left = PyNumber_Float(srcval);
            Py_XDECREF(tmpf);
            if (!av_left) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
            dur_new = PyLong_FromLong(-1);
            if (!dur_new) { Py_DECREF(av_left); Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        }
    }
    Py_ssize_t nex = PyList_GET_SIZE(existing);
    if (strcmp(smode, "refresh") == 0 && nex > 0) {
        PyObject *e = PyList_GET_ITEM(existing, 0);
        if (PyObject_SetAttr(e, k_data, data) < 0) goto ae_fail;
        PyObject *eav = g(e, k_av_left);
        if (!eav) goto ae_fail;
        int is_none = (eav == Py_None);
        Py_DECREF(eav);
        int dpos = PyObject_RichCompareBool(dur_new ? dur_new : duration, m_zero, Py_GT);
        if (dpos < 0) goto ae_fail;
        if (is_none && dpos) {
            long long oldd = 0;
            if (get_ll_attr(e, k_duration, &oldd) < 0) goto ae_fail;
            long long base = oldd > 0 ? oldd : 0;
            long long dur = 0;
            if (obj_to_ll(dur_new ? dur_new : duration, &dur) < 0) goto ae_fail;
            long long nv = base > dur ? base : dur;
            if (set_ll_attr(e, k_duration, nv) < 0) goto ae_fail;
        }
        if (PyObject_SetAttr(e, k_source_uid, source_uid) < 0) goto ae_fail;
        if (PyObject_SetAttr(e, k_source_team, source_team) < 0) goto ae_fail;
        Py_INCREF(e);
        Py_DECREF(av_left); Py_XDECREF(dur_new);
        Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta);
        return e;
    }
    if (strcmp(smode, "stack") == 0 && stack_max > 0 && (long long)nex >= stack_max) {
        int dpos = PyObject_RichCompareBool(dur_new ? dur_new : duration, m_zero, Py_GT);
        if (dpos < 0) goto ae_fail;
        if (dpos) {
            long long dur = 0;
            if (obj_to_ll(dur_new ? dur_new : duration, &dur) < 0) goto ae_fail;
            for (Py_ssize_t i = 0; i < nex; i++) {
                PyObject *e = PyList_GET_ITEM(existing, i);
                long long cur = 0;
                if (get_ll_attr(e, k_duration, &cur) < 0) goto ae_fail;
                if (dur > cur) {
                    if (set_ll_attr(e, k_duration, dur) < 0) goto ae_fail;
                }
            }
        }
        PyObject *e0 = PyList_GET_ITEM(existing, 0);
        Py_INCREF(e0);
        Py_DECREF(av_left); Py_XDECREF(dur_new);
        Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta);
        return e0;
    }
    {
        PyObject *eff = make_effect(eid_obj, key, data, dur_new ? dur_new : duration, source_uid, source_team, av_left);
        Py_DECREF(av_left); Py_XDECREF(dur_new);
        if (!eff) { Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        int rc = list_append_any(effs, eff);
        if (rc < 0) { Py_DECREF(eff); Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta); return NULL; }
        Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta);
        return eff;
    }
ae_fail:
    Py_DECREF(av_left); Py_XDECREF(dur_new);
    Py_DECREF(existing); Py_DECREF(effs); Py_DECREF(eid_obj); Py_DECREF(meta);
    return NULL;
}

static PyObject *
gm_add_effect(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    unsigned char filled[6] = {0};
    static const char *names[6] = {"team", "key", "data", "duration", "source_uid", "source_team"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 6) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2] || !filled[3]) {
        PyErr_SetString(PyExc_TypeError, "add_effect() missing args");
        return NULL;
    }
    PyObject *suid = filled[4] ? slots[4] : s2_neg_one;
    PyObject *stid = filled[5] ? slots[5] : s2_neg_one;
    return add_effect_impl(game, slots[0], slots[1], slots[2], slots[3], suid, stid);
}

/* hit_check 内部实现：*out = 0/1；返回 -1 表示异常 */
static int
hit_check_impl(PyObject *game, PyObject *ctx, PyObject *target, PyObject *meta, int *out)
{
    PyObject *kindv = PyDict_GetItemWithError(meta, s_kind);
    if (!kindv && PyErr_Occurred()) return -1;
    if (kindv) {
        int eq = (kindv == s2_debuff) ? 1 : PyObject_RichCompareBool(kindv, s2_debuff, Py_EQ);
        if (eq < 0) return -1;
        if (eq) {
            PyObject *hand = g(target, k_hand);
            if (!hand) return -1;
            PyObject *hseq = PySequence_List(hand);
            Py_DECREF(hand);
            if (!hseq) return -1;
            Py_ssize_t hn = PyList_GET_SIZE(hseq);
            for (Py_ssize_t i = 0; i < hn; i++) {
                PyObject *c = PyList_GET_ITEM(hseq, i);
                PyObject *ck = g(c, k_key);
                if (!ck) { Py_DECREF(hseq); return -1; }
                int isk = (ck == s2_kafka) ? 1 : PyObject_RichCompareBool(ck, s2_kafka, Py_EQ);
                Py_DECREF(ck);
                if (isk < 0) { Py_DECREF(hseq); return -1; }
                if (!isk) continue;
                PyObject *bound = PyObject_GetAttrString(game, "_card_has_passive");
                if (!bound) { Py_DECREF(hseq); return -1; }
                PyObject *pr = PyObject_CallFunctionObjArgs(bound, c, s2_kafka_immune, NULL);
                Py_DECREF(bound);
                if (!pr) { Py_DECREF(hseq); return -1; }
                int hp = PyObject_IsTrue(pr);
                Py_DECREF(pr);
                if (hp < 0) { Py_DECREF(hseq); return -1; }
                if (!hp) continue;
                /* c.energy = min(energy_cap(c), c.energy + 20) */
                PyObject *en = g(c, k_energy);
                if (!en) { Py_DECREF(hseq); return -1; }
                PyObject *twenty = PyLong_FromLong(20);
                if (!twenty) { Py_DECREF(en); Py_DECREF(hseq); return -1; }
                PyObject *add = PyNumber_Add(en, twenty);
                Py_DECREF(en); Py_DECREF(twenty);
                if (!add) { Py_DECREF(hseq); return -1; }
                long cap = 100;
                if (energy_cap_impl(game, c, &cap) < 0) { Py_DECREF(add); Py_DECREF(hseq); return -1; }
                PyObject *capobj = PyLong_FromLong(cap);
                if (!capobj) { Py_DECREF(add); Py_DECREF(hseq); return -1; }
                int lt = PyObject_RichCompareBool(add, capobj, Py_LT);
                if (lt < 0) { Py_DECREF(add); Py_DECREF(capobj); Py_DECREF(hseq); return -1; }
                PyObject *nv = lt ? add : capobj;
                if (lt) Py_DECREF(capobj); else Py_DECREF(add);
                int rc = PyObject_SetAttr(c, k_energy, nv);
                Py_DECREF(nv);
                if (rc < 0) { Py_DECREF(hseq); return -1; }
                PyObject *msg = PyUnicode_FromString("  \xF0\x9F\x9B\xA1 卡芙卡免疫了负面效果并 +20% 能量");
                if (!msg) { Py_DECREF(hseq); return -1; }
                if (say_and_free(game, msg) < 0) { Py_DECREF(hseq); return -1; }
                Py_DECREF(hseq);
                *out = 0;
                return 0;
            }
            Py_DECREF(hseq);
        }
    }
    /* base = int(meta.get("base_prob", 100)) */
    long long base = 100;
    {
        PyObject *bp = PyDict_GetItemWithError(meta, s2_base_prob);
        if (!bp && PyErr_Occurred()) return -1;
        if (bp) {
            if (obj_to_ll(bp, &base) < 0) return -1;
        }
    }
    PyObject *team = g(ctx, s_team_a);
    if (!team) return -1;
    PyObject *hit = th_effect_sum(team, &s2_HIT_UP, 1);
    Py_DECREF(team);
    if (!hit) return -1;
    PyObject *res = th_effect_sum(target, &s2_RES_UP, 1);
    if (!res) { Py_DECREF(hit); return -1; }
    long long hitv = 0, resv = 0;
    if (obj_to_ll(hit, &hitv) < 0 || obj_to_ll(res, &resv) < 0) {
        Py_DECREF(hit); Py_DECREF(res); return -1;
    }
    Py_DECREF(hit); Py_DECREF(res);
    long long p = base + hitv - resv;
    if (p < 0) p = 0;
    if (p > 100) p = 100;
    PyObject *rng = g(game, s_rng);
    if (!rng) return -1;
    PyObject *rr = g(rng, s2_randrange);
    Py_DECREF(rng);
    if (!rr) return -1;
    PyObject *arg = PyLong_FromLong(1000);
    if (!arg) { Py_DECREF(rr); return -1; }
    PyObject *rv = PyObject_CallFunctionObjArgs(rr, arg, NULL);
    Py_DECREF(arg); Py_DECREF(rr);
    if (!rv) return -1;
    long long r = 0;
    int conv = obj_to_ll(rv, &r);
    Py_DECREF(rv);
    if (conv < 0) return -1;
    *out = (r < p * 10) ? 1 : 0;
    return 0;
}

static PyObject *
gm_hit_check(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *slots[3] = {NULL, NULL, NULL};
    unsigned char filled[3] = {0};
    static const char *names[3] = {"ctx", "target", "meta"};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 3) < 0) return NULL;
    if (!filled[0] || !filled[1] || !filled[2]) { PyErr_SetString(PyExc_TypeError, "hit_check() missing args"); return NULL; }
    int out = 0;
    if (hit_check_impl(game, slots[0], slots[1], slots[2], &out) < 0) return NULL;
    if (out) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

/* =====================================================================
 * 第十一部分：Game 调度层（回合/行动/死亡/目标选择/参数解析 等）C 实现
 * ===================================================================== */
static PyObject *p11_dot2f, *p11_comma, *p11_empty;

static int
p11_obj_eq_cstr(PyObject *o, const char *s)
{
    if (!o || !PyUnicode_Check(o)) return 0;
    const char *u = PyUnicode_AsUTF8(o);
    if (!u) { PyErr_Clear(); return 0; }
    return strcmp(u, s) == 0;
}

static int
p11_attr_eq_cstr(PyObject *o, PyObject *k, const char *s)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    int r = p11_obj_eq_cstr(v, s);
    Py_DECREF(v);
    return r;
}

static PyObject *
p11_dget(PyObject *d, const char *key)
{
    if (!d || !PyDict_Check(d)) return NULL;
    PyObject *v = PyDict_GetItemString(d, key);
    if (!v) return NULL;
    Py_INCREF(v);
    return v;
}

static PyObject *
p11_str(const char *s)
{
    return PyUnicode_FromString(s);
}

static int
p11_acc_fmt(PyObject **acc, PyObject *obj, const char *spec)
{
    PyObject *sp = p11_str(spec);
    if (!sp) return -1;
    PyObject *f = PyObject_Format(obj, sp);
    Py_DECREF(sp);
    if (!f) return -1;
    return acc_add(acc, f);
}


static int
p11_add(PyObject **acc, PyObject *piece)
{
    if (!piece) return -1;
    Py_INCREF(piece);
    return acc_add(acc, piece);
}

static PyObject *
p11_say_and_free(PyObject *game, PyObject *msg)
{
    if (!msg) return NULL;
    if (say_and_free(game, msg) < 0) return NULL;
    Py_RETURN_NONE;
}

/* 调用 team.has_effect(str) -> 0/1，保留错误 */
static int
p11_team_has_effect(PyObject *team, const char *key)
{
    PyObject *ks = p11_str(key);
    if (!ks) return -1;
    PyObject *r = PyObject_CallMethod(team, "has_effect", "O", ks);
    Py_DECREF(ks);
    if (!r) return -1;
    int b = PyObject_IsTrue(r);
    Py_DECREF(r);
    return b;
}

static PyObject *
p11_team_effect_sum(PyObject *team, const char *key)
{
    PyObject *ks = p11_str(key);
    if (!ks) return NULL;
    PyObject *r = PyObject_CallMethod(team, "effect_sum", "O", ks);
    Py_DECREF(ks);
    return r;
}

static int
p11_team_clear_effects(PyObject *team, const char *key)
{
    PyObject *ks = p11_str(key);
    if (!ks) return -1;
    PyObject *r = PyObject_CallMethod(team, "clear_effects", "O", ks);
    Py_DECREF(ks);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

static PyObject *
p11_card_by_uid(PyObject *team, PyObject *uid)
{
    PyObject *hand = g(team, k_hand);
    if (!hand) return NULL;
    PyObject *seq = PySequence_Fast(hand, "hand");
    Py_DECREF(hand);
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *c = PySequence_Fast_GET_ITEM(seq, i);
        PyObject *cu = g(c, k_uid);
        if (!cu) { Py_DECREF(seq); return NULL; }
        int eq = (cu == uid) ? 1 : PyObject_RichCompareBool(cu, uid, Py_EQ);
        Py_DECREF(cu);
        if (eq < 0) { Py_DECREF(seq); return NULL; }
        if (eq) { Py_INCREF(c); Py_DECREF(seq); return c; }
    }
    Py_DECREF(seq);
    Py_RETURN_NONE;
}

static int
p11_card_has_passive(PyObject *game, PyObject *card, const char *trig)
{
    PyObject *ts = p11_str(trig);
    if (!ts) return -1;
    int r = card_has_passive_trigger(game, card, ts);
    Py_DECREF(ts);
    return r;
}

/* 返回 1/0，-1 错误 */
static int
p11_req_ok(PyObject *team, PyObject *sd)
{
    if (!sd || sd == Py_None) return 0;
    PyObject *req = p11_dget(sd, "requires_effect");
    if (req) {
        int tr = PyObject_IsTrue(req);
        if (tr < 0) { Py_DECREF(req); return -1; }
        if (tr) {
            if (!PyUnicode_Check(req)) { Py_DECREF(req); return 0; }
            const char *u = PyUnicode_AsUTF8(req);
            int h = p11_team_has_effect(team, u);
            Py_DECREF(req);
            if (h < 0) return -1;
            if (!h) return 0;
        } else Py_DECREF(req);
    }
    PyObject *blk = p11_dget(sd, "blocked_by_effect");
    if (blk) {
        int tr = PyObject_IsTrue(blk);
        if (tr < 0) { Py_DECREF(blk); return -1; }
        if (tr) {
            if (!PyUnicode_Check(blk)) { Py_DECREF(blk); return 0; }
            const char *u = PyUnicode_AsUTF8(blk);
            int h = p11_team_has_effect(team, u);
            Py_DECREF(blk);
            if (h < 0) return -1;
            if (h) return 0;
        } else Py_DECREF(blk);
    }
    PyObject *mn = p11_dget(sd, "requires_effect_min");
    if (mn) {
        int tr = PyObject_IsTrue(mn);
        if (tr < 0) { Py_DECREF(mn); return -1; }
        if (tr && PyDict_Check(mn)) {
            PyObject *eff = p11_dget(mn, "effect");
            PyObject *minv = p11_dget(mn, "min");
            if (!minv) { minv = m_zero; Py_INCREF(minv); }
            if (!eff) { Py_DECREF(minv); Py_DECREF(mn); return 0; }
            PyObject *mnint = PyNumber_Long(minv);
            Py_DECREF(minv);
            if (!mnint) { Py_DECREF(eff); Py_DECREF(mn); return -1; }
            const char *eu = PyUnicode_Check(eff) ? PyUnicode_AsUTF8(eff) : "";
            PyObject *sum = p11_team_effect_sum(team, eu);
            Py_DECREF(eff);
            if (!sum) { Py_DECREF(mnint); Py_DECREF(mn); return -1; }
            PyObject *cmp = PyObject_RichCompare(sum, mnint, Py_LT);
            Py_DECREF(sum); Py_DECREF(mnint); Py_DECREF(mn);
            if (!cmp) return -1;
            int lt = PyObject_IsTrue(cmp);
            Py_DECREF(cmp);
            if (lt < 0) return -1;
            if (lt) return 0;
        } else {
            if (tr) { Py_DECREF(mn); return -1; }
            Py_DECREF(mn);
        }
    }
    return 1;
}

/* (stars, energy) 比较：<0 / 0 / >0，-2 错误 */
static int
p11_key_cmp(PyObject *c1, PyObject *c2)
{
    PyObject *s1 = g(c1, k_stars), *s2 = g(c2, k_stars);
    if (!s1 || !s2) { Py_XDECREF(s1); Py_XDECREF(s2); return -2; }
    int lt = PyObject_RichCompareBool(s1, s2, Py_LT);
    if (lt < 0) { Py_DECREF(s1); Py_DECREF(s2); return -2; }
    if (lt) { Py_DECREF(s1); Py_DECREF(s2); return -1; }
    int gt = PyObject_RichCompareBool(s1, s2, Py_GT);
    Py_DECREF(s1);
    if (gt < 0) { Py_DECREF(s2); return -2; }
    if (gt) { Py_DECREF(s2); return 1; }
    PyObject *e1 = g(c1, k_energy), *e2 = g(c2, k_energy);
    if (!e1 || !e2) { Py_XDECREF(e1); Py_XDECREF(e2); Py_DECREF(s2); return -2; }
    lt = PyObject_RichCompareBool(e1, e2, Py_LT);
    if (lt < 0) { Py_DECREF(e1); Py_DECREF(e2); Py_DECREF(s2); return -2; }
    if (lt) { Py_DECREF(e1); Py_DECREF(e2); Py_DECREF(s2); return -1; }
    gt = PyObject_RichCompareBool(e1, e2, Py_GT);
    Py_DECREF(e1); Py_DECREF(e2); Py_DECREF(s2);
    if (gt < 0) return -2;
    return gt ? 1 : 0;
}

/* _choose_from_hand(self, team, count, visible, prompt) -> list */
static PyObject *
p11_choose_from_hand(PyObject *game, PyObject *team, PyObject *count_obj, int visible, PyObject *prompt)
{
    PyObject *hand = g(team, k_hand);
    if (!hand) return NULL;
    Py_ssize_t hn = PyObject_Length(hand);
    if (hn < 0) { Py_DECREF(hand); return NULL; }
    long long count = 0;
    if (obj_to_ll(count_obj, &count) < 0) { Py_DECREF(hand); return NULL; }
    if (count > (long long)hn) count = (long long)hn;
    if (count <= 0) { Py_DECREF(hand); return PyList_New(0); }
    PyObject *is_player = g(team, k_is_player);
    if (!is_player) { Py_DECREF(hand); return NULL; }
    int player = PyObject_IsTrue(is_player);
    Py_DECREF(is_player);
    if (player < 0) { Py_DECREF(hand); return NULL; }
    if (player) {
        PyObject *labels = PyList_New(hn);
        if (!labels) { Py_DECREF(hand); return NULL; }
        for (Py_ssize_t i = 0; i < hn; i++) {
            PyObject *c = PyList_GET_ITEM(hand, i);
            PyObject *lab;
            if (visible) {
                lab = PyObject_CallMethod(c, "brief", NULL);
            } else {
                PyObject *msg = NULL;
                if (acc_cstr(&msg, "第") < 0 || acc_ll(&msg, (long long)(i + 1)) < 0 ||
                    acc_cstr(&msg, "张(盲选)") < 0) { Py_XDECREF(msg); Py_DECREF(labels); Py_DECREF(hand); return NULL; }
                lab = msg;
            }
            if (!lab) { Py_DECREF(labels); Py_DECREF(hand); return NULL; }
            PyList_SET_ITEM(labels, i, lab);
        }
        PyObject *ui = g(game, s_ui);
        if (!ui) { Py_DECREF(labels); Py_DECREF(hand); return NULL; }
        PyObject *askfn = PyObject_GetAttrString(ui, "ask_cards");
        Py_DECREF(ui);
        if (!askfn) { Py_DECREF(labels); Py_DECREF(hand); return NULL; }
        PyObject *cnt = PyLong_FromLongLong(count);
        PyObject *args = PyTuple_Pack(2, labels, cnt);
        PyObject *kw = PyDict_New();
        PyObject *pstr = prompt ? Py_NewRef(prompt) : p11_str("");
        if (!cnt || !args || !kw || !pstr) {
            Py_XDECREF(cnt); Py_XDECREF(args); Py_XDECREF(kw); Py_XDECREF(pstr);
            Py_DECREF(askfn); Py_DECREF(labels); Py_DECREF(hand); return NULL;
        }
        PyDict_SetItemString(kw, "prompt", pstr);
        Py_DECREF(pstr);
        PyObject *idxs = PyObject_Call(askfn, args, kw);
        Py_DECREF(askfn); Py_DECREF(args); Py_DECREF(kw); Py_DECREF(cnt);
        Py_DECREF(labels);
        if (!idxs) { Py_DECREF(hand); return NULL; }
        PyObject *out = PyList_New(0);
        if (!out) { Py_DECREF(idxs); Py_DECREF(hand); return NULL; }
        PyObject *iseq = PySequence_Fast(idxs, "idxs");
        Py_DECREF(idxs);
        if (!iseq) { Py_DECREF(out); Py_DECREF(hand); return NULL; }
        Py_ssize_t in = PySequence_Fast_GET_SIZE(iseq);
        for (Py_ssize_t i = 0; i < in && (long long)PyList_GET_SIZE(out) < count; i++) {
            PyObject *iv = PySequence_Fast_GET_ITEM(iseq, i);
            int ge = PyObject_RichCompareBool(m_zero, iv, Py_LE);
            if (ge < 0) goto choose_fail;
            if (!ge) continue;
            PyObject *ir = PyNumber_Index(iv);
            if (!ir) { PyErr_Clear(); continue; }
            long long idx = PyLong_AsLongLong(ir);
            Py_DECREF(ir);
            if (idx == -1 && PyErr_Occurred()) { PyErr_Clear(); continue; }
            if (idx < 0 || idx >= (long long)hn) continue;
            PyObject *c = PyList_GET_ITEM(hand, idx);
            if (PyList_Append(out, c) < 0) goto choose_fail;
        }
        Py_DECREF(iseq); Py_DECREF(hand);
        return out;
choose_fail:
        Py_DECREF(iseq); Py_DECREF(out); Py_DECREF(hand);
        return NULL;
    }
    /* AI：稳定按 (stars, energy) 升序取前 count 张 */
    {
        PyObject **arr = PyMem_Malloc(sizeof(PyObject *) * (size_t)(hn > 0 ? hn : 1));
        if (!arr) { Py_DECREF(hand); return PyErr_NoMemory(); }
        for (Py_ssize_t i = 0; i < hn; i++) arr[i] = Py_NewRef(PyList_GET_ITEM(hand, i));
        for (Py_ssize_t i = 1; i < hn; i++) {
            PyObject *cur = arr[i];
            Py_ssize_t j = i - 1;
            while (j >= 0) {
                int cmp = p11_key_cmp(arr[j], cur);
                if (cmp == -2) {
                    for (Py_ssize_t k = 0; k < hn; k++) Py_DECREF(arr[k]);
                    PyMem_Free(arr); Py_DECREF(hand); return NULL;
                }
                if (cmp <= 0) break;
                arr[j + 1] = arr[j];
                j--;
            }
            arr[j + 1] = cur;
        }
        PyObject *out = PyList_New(0);
        if (!out) {
            for (Py_ssize_t k = 0; k < hn; k++) Py_DECREF(arr[k]);
            PyMem_Free(arr); Py_DECREF(hand); return NULL;
        }
        for (Py_ssize_t i = 0; i < hn; i++) {
            if (i < (Py_ssize_t)count) {
                if (PyList_Append(out, arr[i]) < 0) {
                    Py_DECREF(out);
                    for (Py_ssize_t k = 0; k < hn; k++) Py_DECREF(arr[k]);
                    PyMem_Free(arr); Py_DECREF(hand); return NULL;
                }
            }
            Py_DECREF(arr[i]);
        }
        PyMem_Free(arr); Py_DECREF(hand);
        return out;
    }
}

static PyObject *
p11_team_label(PyObject *t)
{
    PyObject *name = g(t, k_name);
    PyObject *hand = g(t, k_hand);
    if (!name || !hand) { Py_XDECREF(name); Py_XDECREF(hand); return NULL; }
    Py_ssize_t n = PyObject_Length(hand);
    Py_DECREF(hand);
    if (n < 0) { Py_DECREF(name); return NULL; }
    PyObject *msg = NULL;
    if (p11_add(&msg, name) < 0 || acc_cstr(&msg, "(") < 0 ||
        acc_ll(&msg, (long long)n) < 0 || acc_cstr(&msg, "张)") < 0) {
        Py_XDECREF(msg); return NULL;
    }
    return msg;
}

static PyObject *
p11_join_team_names(PyObject *targets)
{
    PyObject *seq = PySequence_Fast(targets, "targets");
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject *lst = PyList_New(n);
    if (!lst) { Py_DECREF(seq); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PySequence_Fast_GET_ITEM(seq, i);
        PyObject *nm = g(t, k_name);
        if (!nm) { Py_DECREF(lst); Py_DECREF(seq); return NULL; }
        PyList_SET_ITEM(lst, i, nm);
    }
    Py_DECREF(seq);
    if (!p11_comma) { p11_comma = p11_str(", "); if (!p11_comma) { Py_DECREF(lst); return NULL; } }
    PyObject *r = PyUnicode_Join(p11_comma, lst);
    Py_DECREF(lst);
    return r;
}

static PyObject *
p11_choose_targets(PyObject *game, PyObject *team, PyObject *needs_obj, int any_flag)
{
    long long needs = 0;
    if (obj_to_ll(needs_obj, &needs) < 0) return NULL;
    if (needs <= 0) return PyList_New(0);
    PyObject *pool = NULL, *enemies = alive_enemies_impl(game, team);
    if (!enemies) return NULL;
    if (any_flag) {
        pool = PyList_New(0);
        if (!pool) { Py_DECREF(enemies); return NULL; }
        if (PyList_Append(pool, team) < 0) { Py_DECREF(pool); Py_DECREF(enemies); return NULL; }
        Py_ssize_t en0 = PyList_GET_SIZE(enemies);
        for (Py_ssize_t i = 0; i < en0; i++) {
            if (PyList_Append(pool, PyList_GET_ITEM(enemies, i)) < 0) {
                Py_DECREF(pool); Py_DECREF(enemies); return NULL;
            }
        }
    } else {
        pool = PySequence_List(enemies);
        if (!pool) { Py_DECREF(enemies); return NULL; }
    }
    int en = PyObject_Length(enemies);
    if (en < 0) { Py_DECREF(pool); Py_DECREF(enemies); return NULL; }
    if (!any_flag && en == 0) { Py_DECREF(pool); Py_DECREF(enemies); return pool; }
    PyObject *taunt = taunt_source_impl(game, team);
    if (!taunt) { Py_DECREF(pool); Py_DECREF(enemies); return NULL; }
    if (taunt != Py_None) {
        PyObject *np = PyList_New(0);
        if (!np) { Py_DECREF(taunt); Py_DECREF(pool); Py_DECREF(enemies); return NULL; }
        if (any_flag) {
            if (PyList_Append(np, team) < 0) { Py_DECREF(np); Py_DECREF(taunt); Py_DECREF(pool); Py_DECREF(enemies); return NULL; }
        }
        if (PyList_Append(np, taunt) < 0) { Py_DECREF(np); Py_DECREF(taunt); Py_DECREF(pool); Py_DECREF(enemies); return NULL; }
        Py_DECREF(pool);
        pool = np;
    }
    Py_DECREF(taunt);
    Py_DECREF(enemies);
    PyObject *names = PyList_New(0);
    if (!names) { Py_DECREF(pool); return NULL; }
    Py_ssize_t pn = PyList_GET_SIZE(pool);
    for (Py_ssize_t i = 0; i < pn; i++) {
        PyObject *lab = p11_team_label(PyList_GET_ITEM(pool, i));
        if (!lab) { Py_DECREF(names); Py_DECREF(pool); return NULL; }
        if (PyList_Append(names, lab) < 0) { Py_DECREF(lab); Py_DECREF(names); Py_DECREF(pool); return NULL; }
        Py_DECREF(lab);
    }
    PyObject *ui = g(game, s_ui);
    if (!ui) { Py_DECREF(names); Py_DECREF(pool); return NULL; }
    PyObject *askfn = PyObject_GetAttrString(ui, "ask_targets");
    Py_DECREF(ui);
    if (!askfn) { Py_DECREF(names); Py_DECREF(pool); return NULL; }
    PyObject *args = PyTuple_Pack(2, names, needs_obj);
    PyObject *kw = PyDict_New();
    PyObject *tname = g(team, k_name);
    PyObject *prompt = NULL;
    if (!args || !kw || !tname) { Py_XDECREF(args); Py_XDECREF(kw); Py_XDECREF(tname); Py_DECREF(askfn); Py_DECREF(names); Py_DECREF(pool); return NULL; }
    if (p11_add(&prompt, tname) < 0) { Py_XDECREF(prompt); Py_DECREF(tname); Py_DECREF(args); Py_DECREF(kw); Py_DECREF(askfn); Py_DECREF(names); Py_DECREF(pool); return NULL; }
    Py_DECREF(tname);
    if (any_flag) {
        if (acc_cstr(&prompt, " 选择目标（可为自己）") < 0) goto ct_fail;
    } else {
        if (acc_cstr(&prompt, " 选择敌方目标") < 0) goto ct_fail;
    }
    PyDict_SetItemString(kw, "prompt", prompt);
    Py_DECREF(prompt); prompt = NULL;
    PyObject *idxs = PyObject_Call(askfn, args, kw);
    Py_DECREF(askfn); Py_DECREF(args); Py_DECREF(kw); Py_DECREF(names);
    if (!idxs) { Py_DECREF(pool); return NULL; }
    PyObject *out = PyList_New(0);
    PyObject *iseq = PySequence_Fast(idxs, "idxs");
    Py_DECREF(idxs);
    if (!out || !iseq) { Py_XDECREF(out); Py_XDECREF(iseq); Py_DECREF(pool); return NULL; }
    Py_ssize_t in = PySequence_Fast_GET_SIZE(iseq);
    for (Py_ssize_t i = 0; i < in; i++) {
        PyObject *iv = PySequence_Fast_GET_ITEM(iseq, i);
        PyObject *t = PyObject_GetItem(pool, iv);
        if (!t) { Py_DECREF(out); Py_DECREF(iseq); Py_DECREF(pool); return NULL; }
        if (PyList_Append(out, t) < 0) { Py_DECREF(t); Py_DECREF(out); Py_DECREF(iseq); Py_DECREF(pool); return NULL; }
        Py_DECREF(t);
    }
    Py_DECREF(iseq); Py_DECREF(pool);
    return out;
ct_fail:
    Py_XDECREF(prompt); Py_DECREF(args); Py_DECREF(kw); Py_DECREF(askfn); Py_DECREF(names); Py_DECREF(pool);
    return NULL;
}

/* _alloc_total(self, alloc, team, card, args) -> int */
static PyObject *
p11_alloc_total(PyObject *alloc, PyObject *team, PyObject *card, PyObject *args)
{
    PyObject *total = NULL;
    PyObject *fe = p11_dget(alloc, "from_effect");
    if (fe) {
        const char *u = PyUnicode_Check(fe) ? PyUnicode_AsUTF8(fe) : "";
        total = p11_team_effect_sum(team, u);
        Py_DECREF(fe);
    } else {
        PyObject *fm = p11_dget(alloc, "from_mem");
        if (fm) {
            PyObject *idx = PyNumber_Long(fm);
            Py_DECREF(fm);
            if (!idx) return NULL;
            long long i = PyLong_AsLongLong(idx);
            Py_DECREF(idx);
            if (i == -1 && PyErr_Occurred()) return NULL;
            PyObject *mem = g(card, k_mem);
            if (!mem) return NULL;
            PyObject *v = PyObject_GetItem(mem, idx); /* reuse idx? no idx freed: rebuild */
            Py_DECREF(mem);
            if (!v) { return NULL; }
            total = PyNumber_Long(v);
            Py_DECREF(v);
        } else {
            PyObject *fa = p11_dget(alloc, "from_arg");
            if (fa) {
                PyObject *idx = PyNumber_Long(fa);
                Py_DECREF(fa);
                if (!idx) return NULL;
                long long i = PyLong_AsLongLong(idx);
                Py_DECREF(idx);
                if (i == -1 && PyErr_Occurred()) return NULL;
                Py_ssize_t an = PyObject_Length(args);
                if (an < 0) return NULL;
                if (i >= 0 && i < (long long)an) {
                    PyObject *v = PySequence_GetItem(args, i);
                    if (!v) return NULL;
                    total = PyNumber_Long(v);
                    Py_DECREF(v);
                } else {
                    total = PyLong_FromLong(0);
                }
            } else {
                total = PyLong_FromLong(0);
            }
        }
    }
    if (!total) return NULL;
    PyObject *mul = p11_dget(alloc, "mul");
    if (!mul) { mul = m_one; Py_INCREF(mul); }
    PyObject *plus = p11_dget(alloc, "plus");
    if (!plus) { plus = m_zero; Py_INCREF(plus); }
    PyObject *t1 = PyNumber_Multiply(total, mul);
    Py_DECREF(total); Py_DECREF(mul);
    if (!t1) { Py_DECREF(plus); return NULL; }
    PyObject *t2 = PyNumber_Add(t1, plus);
    Py_DECREF(t1); Py_DECREF(plus);
    if (!t2) return NULL;
    int neg = PyObject_RichCompareBool(t2, m_zero, Py_LT);
    if (neg < 0) { Py_DECREF(t2); return NULL; }
    if (neg) { Py_DECREF(t2); return PyLong_FromLong(0); }
    return t2;
}

static PyObject *
p11_int_obj(PyObject *o)
{
    return PyNumber_Long(o);
}

static PyObject *
p11_ask1(PyObject *game, PyObject *labels, PyObject *prompt)
{
    PyObject *ui = g(game, s_ui);
    if (!ui) return NULL;
    PyObject *askfn = PyObject_GetAttrString(ui, "ask");
    Py_DECREF(ui);
    if (!askfn) return NULL;
    PyObject *args = PyTuple_Pack(1, labels);
    PyObject *kw = PyDict_New();
    if (!args || !kw) { Py_XDECREF(args); Py_XDECREF(kw); Py_DECREF(askfn); return NULL; }
    PyDict_SetItemString(kw, "prompt", prompt);
    PyObject *r = PyObject_Call(askfn, args, kw);
    Py_DECREF(askfn); Py_DECREF(args); Py_DECREF(kw);
    return r;
}

static PyObject *
p11_pick_by_idx(PyObject *lst, PyObject *idx)
{
    if (idx == Py_None) {
        if (PyList_GET_SIZE(lst) == 0) {
            PyErr_SetString(PyExc_IndexError, "list index out of range");
            return NULL;
        }
        return Py_NewRef(PyList_GET_ITEM(lst, 0));
    }
    return PyObject_GetItem(lst, idx);
}

static PyObject *
p11_range_strs(long long lo, long long hi)
{
    Py_ssize_t cnt = 0;
    if (hi >= lo) {
        long long span = hi - lo + 1;
        if (span > 1000000) span = 1000000;
        cnt = (Py_ssize_t)span;
    }
    PyObject *lst = PyList_New(cnt);
    if (!lst) return NULL;
    for (Py_ssize_t i = 0; i < cnt; i++) {
        PyObject *num = PyLong_FromLongLong(lo + (long long)i);
        if (!num) { Py_DECREF(lst); return NULL; }
        PyObject *sv = PyObject_Str(num);
        Py_DECREF(num);
        if (!sv) { Py_DECREF(lst); return NULL; }
        PyList_SET_ITEM(lst, i, sv);
    }
    return lst;
}

/* _resolve_args(self, team, card, sd, targets, args) -> list[int] */
static PyObject *
p11_resolve_args(PyObject *game, PyObject *team, PyObject *card, PyObject *sd,
                 PyObject *targets, PyObject *args)
{
    if (args && args != Py_None) {
        int tr = PyObject_IsTrue(args);
        if (tr < 0) return NULL;
        if (tr) return PySequence_List(args);
    }
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    PyObject *is_player = g(team, k_is_player);
    if (!is_player) { Py_DECREF(out); return NULL; }
    int player = PyObject_IsTrue(is_player);
    Py_DECREF(is_player);
    if (player < 0) { Py_DECREF(out); return NULL; }
    PyObject *alist = p11_dget(sd, "args");
    PyObject *aseq = NULL;
    if (alist) {
        int tr = PyObject_IsTrue(alist);
        if (tr < 0) { Py_DECREF(alist); Py_DECREF(out); return NULL; }
        if (tr) aseq = PySequence_Fast(alist, "args");
        Py_DECREF(alist);
        if (tr && !aseq) { Py_DECREF(out); return NULL; }
    }
    if (aseq) {
        Py_ssize_t an = PySequence_Fast_GET_SIZE(aseq);
        for (Py_ssize_t ai = 0; ai < an; ai++) {
            PyObject *a = PySequence_Fast_GET_ITEM(aseq, ai);
            PyObject *choices = p11_dget(a, "choices");
            if (choices) {
                PyObject *cl = PySequence_List(choices);
                Py_DECREF(choices);
                if (!cl) goto ra_fail;
                if (player) {
                    PyObject *strs = PyList_New(PyList_GET_SIZE(cl));
                    if (!strs) { Py_DECREF(cl); goto ra_fail; }
                    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(cl); i++) {
                        PyObject *sv = PyObject_Str(PyList_GET_ITEM(cl, i));
                        if (!sv) { Py_DECREF(strs); Py_DECREF(cl); goto ra_fail; }
                        PyList_SET_ITEM(strs, i, sv);
                    }
                    PyObject *pr = p11_dget(a, "prompt");
                    if (!pr) { pr = p11_str("参数"); if (!pr) { Py_DECREF(strs); Py_DECREF(cl); goto ra_fail; } }
                    PyObject *idx = p11_ask1(game, strs, pr);
                    Py_DECREF(strs); Py_DECREF(pr);
                    if (!idx) { Py_DECREF(cl); goto ra_fail; }
                    PyObject *sel = p11_pick_by_idx(cl, idx);
                    Py_DECREF(idx);
                    if (!sel) { Py_DECREF(cl); goto ra_fail; }
                    PyObject *iv = p11_int_obj(sel);
                    Py_DECREF(sel); Py_DECREF(cl);
                    if (!iv) goto ra_fail;
                    if (PyList_Append(out, iv) < 0) { Py_DECREF(iv); goto ra_fail; }
                    Py_DECREF(iv);
                } else {
                    if (PyList_GET_SIZE(cl) == 0) {
                        PyErr_SetString(PyExc_IndexError, "list index out of range");
                        Py_DECREF(cl); goto ra_fail;
                    }
                    PyObject *aiv = p11_dget(a, "ai");
                    PyObject *src = aiv ? aiv : Py_NewRef(PyList_GET_ITEM(cl, 0));
                    PyObject *iv = p11_int_obj(src);
                    Py_DECREF(src); Py_DECREF(cl);
                    if (!iv) goto ra_fail;
                    if (PyList_Append(out, iv) < 0) { Py_DECREF(iv); goto ra_fail; }
                    Py_DECREF(iv);
                }
                continue;
            }
            PyObject *lo_o = p11_dget(a, "min");
            PyObject *lo_num;
            if (lo_o) { lo_num = p11_int_obj(lo_o); Py_DECREF(lo_o); if (!lo_num) goto ra_fail; }
            else { lo_num = PyLong_FromLong(0); if (!lo_num) goto ra_fail; }
            PyObject *hi_o = p11_dget(a, "max");
            PyObject *hi_num;
            if (hi_o) { hi_num = p11_int_obj(hi_o); Py_DECREF(hi_o); if (!hi_num) { Py_DECREF(lo_num); goto ra_fail; } }
            else { hi_num = Py_NewRef(lo_num); }
            long long lo = PyLong_AsLongLong(lo_num);
            long long hi = PyLong_AsLongLong(hi_num);
            Py_DECREF(lo_num); Py_DECREF(hi_num);
            if ((lo == -1 || hi == -1) && PyErr_Occurred()) goto ra_fail;
            PyObject *fth = p11_dget(a, "from_target_hand");
            if (fth) {
                PyObject *ti_o = p11_int_obj(fth);
                Py_DECREF(fth);
                if (!ti_o) goto ra_fail;
                long long ti = PyLong_AsLongLong(ti_o);
                Py_DECREF(ti_o);
                if (ti == -1 && PyErr_Occurred()) goto ra_fail;
                Py_ssize_t tn = PyObject_Length(targets);
                if (tn < 0) goto ra_fail;
                if (ti < (long long)tn) {
                    PyObject *tgt = PySequence_GetItem(targets, ti);
                    if (!tgt) goto ra_fail;
                    if (tgt == Py_None) {
                        hi = 0;
                    } else {
                        PyObject *th = g(tgt, k_hand);
                        if (!th) { Py_DECREF(tgt); goto ra_fail; }
                        Py_ssize_t hn = PyObject_Length(th);
                        Py_DECREF(th);
                        if (hn < 0) { Py_DECREF(tgt); goto ra_fail; }
                        hi = (long long)hn;
                    }
                    Py_DECREF(tgt);
                } else {
                    hi = 0;
                }
            }
            if (player) {
                PyObject *opts = p11_range_strs(lo, hi);
                if (!opts) goto ra_fail;
                PyObject *pr = p11_dget(a, "prompt");
                if (!pr) { pr = p11_str("参数"); if (!pr) { Py_DECREF(opts); goto ra_fail; } }
                PyObject *idx = p11_ask1(game, opts, pr);
                Py_DECREF(pr);
                if (!idx) { Py_DECREF(opts); goto ra_fail; }
                PyObject *selv = p11_pick_by_idx(opts, idx);
                Py_DECREF(idx);
                if (!selv) { Py_DECREF(opts); goto ra_fail; }
                PyObject *iv = p11_int_obj(selv);
                Py_DECREF(selv); Py_DECREF(opts);
                if (!iv) goto ra_fail;
                if (PyList_Append(out, iv) < 0) { Py_DECREF(iv); goto ra_fail; }
                Py_DECREF(iv);
            } else {
                PyObject *aiv = p11_dget(a, "ai");
                PyObject *dv;
                if (aiv) { dv = p11_int_obj(aiv); Py_DECREF(aiv); }
                else { dv = PyLong_FromLongLong(lo); }
                if (!dv) goto ra_fail;
                long long dvv = PyLong_AsLongLong(dv);
                Py_DECREF(dv);
                if (dvv == -1 && PyErr_Occurred()) goto ra_fail;
                long long mn = dvv < lo ? lo : dvv;
                long long res = mn > hi ? hi : mn;
                PyObject *iv = PyLong_FromLongLong(res);
                if (!iv) goto ra_fail;
                if (PyList_Append(out, iv) < 0) { Py_DECREF(iv); goto ra_fail; }
                Py_DECREF(iv);
            }
        }
        Py_DECREF(aseq); aseq = NULL;
    }
    PyObject *alloc = p11_dget(sd, "alloc");
    if (alloc) {
        int tr = PyObject_IsTrue(alloc);
        if (tr < 0) { Py_DECREF(alloc); goto ra_fail; }
        if (tr) {
            PyObject *total = p11_alloc_total(alloc, team, card, out);
            if (!total) { Py_DECREF(alloc); goto ra_fail; }
            PyObject *slots_o = p11_dget(alloc, "slots");
            PyObject *slots_i = slots_o ? p11_int_obj(slots_o) : PyLong_FromLong(3);
            Py_XDECREF(slots_o);
            if (!slots_i) { Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
            long long slots = PyLong_AsLongLong(slots_i);
            Py_DECREF(slots_i);
            if (slots == -1 && PyErr_Occurred()) { Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
            PyObject *total_i = p11_int_obj(total);
            if (!total_i) { Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
            long long total_v = PyLong_AsLongLong(total_i);
            Py_DECREF(total_i);
            if (total_v == -1 && PyErr_Occurred()) { Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
            if (player) {
                long long remain = total_v;
                for (long long i = 0; i < slots; i++) {
                    if (i == slots - 1) {
                        PyObject *rv = PyLong_FromLongLong(remain);
                        if (!rv || PyList_Append(out, rv) < 0) { Py_XDECREF(rv); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                        Py_DECREF(rv);
                        break;
                    }
                    PyObject *opts = p11_range_strs(0, remain);
                    if (!opts) { Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    PyObject *label;
                    Py_ssize_t tn2 = PyObject_Length(targets);
                    if (tn2 < 0) { Py_DECREF(opts); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    if (i < (long long)tn2) {
                        PyObject *titem = PySequence_GetItem(targets, i);
                        if (!titem) { Py_DECREF(opts); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                        if (titem == Py_None) {
                            Py_DECREF(titem);
                            label = NULL;
                            if (acc_cstr(&label, "T") < 0 || acc_ll(&label, i + 1) < 0) { Py_XDECREF(label); Py_DECREF(opts); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                        } else {
                            label = p11_team_label(titem);
                            Py_DECREF(titem);
                            if (!label) { Py_DECREF(opts); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                        }
                    } else {
                        label = NULL;
                        if (acc_cstr(&label, "T") < 0 || acc_ll(&label, i + 1) < 0) { Py_XDECREF(label); Py_DECREF(opts); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    }
                    PyObject *prompt = NULL;
                    if (acc_cstr(&prompt, "分配伤害给 ") < 0 || p11_add(&prompt, label) < 0 ||
                        acc_cstr(&prompt, "（总 ") < 0 || acc_ll(&prompt, total_v) < 0 ||
                        acc_cstr(&prompt, "，剩余 ") < 0 || acc_ll(&prompt, remain) < 0 ||
                        acc_cstr(&prompt, "）") < 0) {
                        Py_XDECREF(prompt); Py_DECREF(label); Py_DECREF(opts); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail;
                    }
                    Py_DECREF(label);
                    PyObject *idx = p11_ask1(game, opts, prompt);
                    Py_DECREF(prompt);
                    if (!idx) { Py_DECREF(opts); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    PyObject *sv = p11_pick_by_idx(opts, idx);
                    Py_DECREF(idx);
                    if (!sv) { Py_DECREF(opts); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    PyObject *iv = p11_int_obj(sv);
                    Py_DECREF(sv); Py_DECREF(opts);
                    if (!iv) { Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    long long vv = PyLong_AsLongLong(iv);
                    Py_DECREF(iv);
                    if (vv == -1 && PyErr_Occurred()) { Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    PyObject *ov = PyLong_FromLongLong(vv);
                    if (!ov || PyList_Append(out, ov) < 0) { Py_XDECREF(ov); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    Py_DECREF(ov);
                    remain -= vv;
                }
            } else {
                if (PyList_Append(out, total) < 0) { Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                for (long long i = 1; i < slots; i++) {
                    PyObject *z = PyLong_FromLong(0);
                    if (!z || PyList_Append(out, z) < 0) { Py_XDECREF(z); Py_DECREF(total); Py_DECREF(alloc); goto ra_fail; }
                    Py_DECREF(z);
                }
            }
            Py_DECREF(total); Py_DECREF(alloc);
        } else {
            Py_DECREF(alloc);
        }
    }
    return out;
ra_fail:
    Py_XDECREF(aseq);
    Py_DECREF(out);
    return NULL;
}

/* _consume_effect(self, team, consume) */
static int
p11_consume_effect(PyObject *team, PyObject *consume)
{
    if (!consume || consume == Py_None) return 0;
    int tr = PyObject_IsTrue(consume);
    if (tr < 0) return -1;
    if (!tr) return 0;
    PyObject *effkey = PyDict_GetItemString(consume, "effect");
    if (!effkey) { PyErr_SetString(PyExc_KeyError, "effect"); return -1; }
    Py_INCREF(effkey);
    PyObject *effects = g(team, k_effects);
    if (!effects) { Py_DECREF(effkey); return -1; }
    PyObject *effs = PyList_New(0);
    if (!effs) { Py_DECREF(effects); Py_DECREF(effkey); return -1; }
    Py_ssize_t en = PyObject_Length(effects);
    if (en < 0) { Py_DECREF(effs); Py_DECREF(effects); Py_DECREF(effkey); return -1; }
    for (Py_ssize_t i = 0; i < en; i++) {
        PyObject *e = PySequence_GetItem(effects, i);
        if (!e) goto ce_fail;
        PyObject *ek = g(e, k_key);
        if (!ek) { Py_DECREF(e); goto ce_fail; }
        int eq = (ek == effkey) ? 1 : PyObject_RichCompareBool(ek, effkey, Py_EQ);
        Py_DECREF(ek);
        if (eq < 0) { Py_DECREF(e); goto ce_fail; }
        if (eq) {
            if (PyList_Append(effs, e) < 0) { Py_DECREF(e); goto ce_fail; }
        }
        Py_DECREF(e);
    }
    Py_DECREF(effkey); effkey = NULL;
    PyObject *amt_o = PyDict_GetItemString(consume, "amount");
    long long amt = 1;
    if (amt_o) {
        PyObject *ai = p11_int_obj(amt_o);
        if (!ai) goto ce_fail;
        amt = PyLong_AsLongLong(ai);
        Py_DECREF(ai);
        if (amt == -1 && PyErr_Occurred()) goto ce_fail;
    }
    for (long long k = 0; k < amt; k++) {
        Py_ssize_t sz = PyList_GET_SIZE(effs);
        if (sz <= 0) continue;
        PyObject *e = Py_NewRef(PyList_GET_ITEM(effs, sz - 1));
        if (PySequence_DelItem(effs, sz - 1) < 0) { Py_DECREF(e); goto ce_fail; }
        if (py_list_remove(effects, e) < 0) { Py_DECREF(e); goto ce_fail; }
        Py_DECREF(e);
    }
    Py_DECREF(effs); Py_DECREF(effects);
    return 0;
ce_fail:
    Py_XDECREF(effkey); Py_XDECREF(effs); Py_XDECREF(effects);
    return -1;
}

/* gain_strange_energy(self, team) */
static int
p11_gain_strange_energy(PyObject *team)
{
    PyObject *se = g(team, k_strange_energy);
    if (!se) return -1;
    PyObject *ns = PyNumber_Add(se, m_one);
    Py_DECREF(se);
    if (!ns) return -1;
    int rc = PyObject_SetAttr(team, k_strange_energy, ns);
    Py_DECREF(ns);
    return rc;
}

/* _use_strange_energy(self, team, use) -> int */
static PyObject *
p11_use_strange_energy(PyObject *game, PyObject *team, PyObject *use_arg)
{
    PyObject *u0;
    if (!use_arg || use_arg == Py_None) { u0 = Py_NewRef(m_zero); }
    else {
        int tr = PyObject_IsTrue(use_arg);
        if (tr < 0) return NULL;
        if (tr) u0 = PyNumber_Long(use_arg);
        else u0 = Py_NewRef(m_zero);
        if (!u0) return NULL;
    }
    PyObject *se = g(team, k_strange_energy);
    if (!se) { Py_DECREF(u0); return NULL; }
    /* min(u, se) */
    int lt = PyObject_RichCompareBool(se, u0, Py_LT);
    if (lt < 0) { Py_DECREF(u0); Py_DECREF(se); return NULL; }
    PyObject *mn = lt ? Py_NewRef(se) : Py_NewRef(u0);
    /* max(0, mn) */
    int gt = PyObject_RichCompareBool(mn, m_zero, Py_GT);
    if (gt < 0) { Py_DECREF(mn); Py_DECREF(u0); Py_DECREF(se); return NULL; }
    PyObject *res = gt ? Py_NewRef(mn) : Py_NewRef(m_zero);
    Py_DECREF(mn); Py_DECREF(u0);
    /* if use > 0 */
    int pos = PyObject_RichCompareBool(res, m_zero, Py_GT);
    if (pos < 0) { Py_DECREF(res); Py_DECREF(se); return NULL; }
    if (pos) {
        PyObject *nse = PyNumber_Subtract(se, res);
        if (!nse) { Py_DECREF(res); Py_DECREF(se); return NULL; }
        if (PyObject_SetAttr(team, k_strange_energy, nse) < 0) { Py_DECREF(nse); Py_DECREF(res); Py_DECREF(se); return NULL; }
        Py_DECREF(nse);
        PyObject *gk = g(team, k_gamble_k);
        if (!gk) { Py_DECREF(res); Py_DECREF(se); return NULL; }
        PyObject *ngk = PyNumber_Add(gk, res);
        Py_DECREF(gk);
        if (!ngk) { Py_DECREF(res); Py_DECREF(se); return NULL; }
        if (PyObject_SetAttr(team, k_gamble_k, ngk) < 0) { Py_DECREF(ngk); Py_DECREF(res); Py_DECREF(se); return NULL; }
        PyObject *name = g(team, k_name);
        if (!name) { Py_DECREF(ngk); Py_DECREF(res); Py_DECREF(se); return NULL; }
        PyObject *msg = NULL;
        if (!p11_dot2f) { p11_dot2f = p11_str(".2f"); if (!p11_dot2f) { Py_DECREF(name); Py_DECREF(ngk); Py_DECREF(res); Py_DECREF(se); return NULL; } }
        if (acc_cstr(&msg, "  \xF0\x9F\x8E\xB2 ") < 0 || p11_add(&msg, name) < 0 ||
            acc_cstr(&msg, " 投入 ") < 0 || acc_obj(&msg, res) < 0 ||
            acc_cstr(&msg, " 个奇异能量 → k=") < 0 || p11_acc_fmt(&msg, ngk, ".2f") < 0) {
            Py_XDECREF(msg); Py_DECREF(name); Py_DECREF(ngk); Py_DECREF(res); Py_DECREF(se); return NULL;
        }
        Py_DECREF(name); Py_DECREF(ngk);
        if (say_and_free(game, msg) < 0) { Py_DECREF(res); Py_DECREF(se); return NULL; }
    }
    Py_DECREF(se);
    return res;
}

/* _gamble_times(self, src) -> int */
static PyObject *
p11_gamble_times(PyObject *game, PyObject *src)
{
    PyObject *variant = PyObject_GetAttrString(game, "variant");
    if (!variant) return NULL;
    PyObject *base = PyObject_GetAttrString(variant, "gamble_base");
    PyObject *coef = PyObject_GetAttrString(variant, "gamble_k_coef");
    Py_DECREF(variant);
    if (!base || !coef) { Py_XDECREF(base); Py_XDECREF(coef); return NULL; }
    PyObject *gk = g(src, k_gamble_k);
    if (!gk) { Py_DECREF(base); Py_DECREF(coef); return NULL; }
    PyObject *prod = PyNumber_Multiply(coef, gk);
    Py_DECREF(coef);
    if (!prod) { Py_DECREF(base); Py_DECREF(gk); return NULL; }
    PyObject *p = PyNumber_Add(base, prod);
    Py_DECREF(base); Py_DECREF(prod);
    if (!p) { Py_DECREF(gk); return NULL; }
    PyObject *times = PyNumber_Long(p);
    if (!times) { Py_DECREF(p); Py_DECREF(gk); return NULL; }
    PyObject *frac = PyNumber_Subtract(p, times);
    if (!frac) { Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
    int fgt = PyObject_RichCompareBool(frac, f_eps, Py_GT);
    if (fgt < 0) { Py_DECREF(frac); Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
    if (fgt) {
        PyObject *rng = PyObject_GetAttrString(game, "rng");
        if (!rng) { Py_DECREF(frac); Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
        PyObject *rv = PyObject_CallMethod(rng, "random", NULL);
        Py_DECREF(rng);
        if (!rv) { Py_DECREF(frac); Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
        int lt = PyObject_RichCompareBool(rv, frac, Py_LT);
        Py_DECREF(rv);
        if (lt < 0) { Py_DECREF(frac); Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
        if (lt) {
            PyObject *nt = PyNumber_Add(times, m_one);
            Py_DECREF(times);
            times = nt;
            if (!times) { Py_DECREF(frac); Py_DECREF(p); Py_DECREF(gk); return NULL; }
        }
    }
    Py_DECREF(frac);
    long long tv = PyLong_AsLongLong(times);
    if (tv == -1 && PyErr_Occurred()) { Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
    int hit = tv > 0;
    PyObject *keep = PyFloat_FromDouble(hit ? 0.10 : 0.30);
    if (!keep) { Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
    PyObject *newk = PyNumber_Multiply(gk, keep);
    Py_DECREF(keep);
    if (!newk) { Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
    if (PyObject_SetAttr(src, k_gamble_k, newk) < 0) { Py_DECREF(newk); Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
    /* round(p*100) */
    PyObject *hundred = PyLong_FromLong(100);
    if (!hundred) { Py_DECREF(newk); Py_DECREF(times); Py_DECREF(p); Py_DECREF(gk); return NULL; }
    PyObject *p100 = PyNumber_Multiply(p, hundred);
    Py_DECREF(hundred); Py_DECREF(p);
    if (!p100) { Py_DECREF(newk); Py_DECREF(times); Py_DECREF(gk); return NULL; }
    PyObject *bi = PyEval_GetBuiltins();
    PyObject *rfn = PyDict_GetItemString(bi, "round");
    PyObject *rnd = rfn ? PyObject_CallOneArg(rfn, p100) : NULL;
    Py_DECREF(p100);
    if (!rnd) { Py_DECREF(newk); Py_DECREF(times); Py_DECREF(gk); return NULL; }
    PyObject *name = g(src, k_name);
    if (!name) { Py_DECREF(rnd); Py_DECREF(newk); Py_DECREF(times); Py_DECREF(gk); return NULL; }
    PyObject *msg = NULL;
    if (acc_cstr(&msg, "  \xF0\x9F\x8E\xB2 赌命：k=") < 0 || p11_acc_fmt(&msg, gk, ".2f") < 0 ||
        acc_cstr(&msg, " → 总概率") < 0 || acc_obj(&msg, rnd) < 0 ||
        acc_cstr(&msg, "% → ") < 0) {
        Py_XDECREF(msg); Py_DECREF(name); Py_DECREF(rnd); Py_DECREF(newk); Py_DECREF(times); Py_DECREF(gk); return NULL;
    }
    if (hit) {
        if (acc_cstr(&msg, "本次造成 ") < 0 || acc_obj(&msg, times) < 0 ||
            acc_cstr(&msg, " 次伤害（k 保留 10% → ") < 0 || p11_acc_fmt(&msg, newk, ".2f") < 0 ||
            acc_cstr(&msg, "）") < 0) goto gt_fail;
    } else {
        if (acc_cstr(&msg, "判定失败，不造成伤害（k 保留 30% → ") < 0 || p11_acc_fmt(&msg, newk, ".2f") < 0 ||
            acc_cstr(&msg, "）") < 0) goto gt_fail;
    }
    Py_DECREF(name); Py_DECREF(rnd); Py_DECREF(newk); Py_DECREF(gk);
    if (say_and_free(game, msg) < 0) { Py_DECREF(times); return NULL; }
    return times;
gt_fail:
    Py_XDECREF(msg); Py_DECREF(name); Py_DECREF(rnd); Py_DECREF(newk); Py_DECREF(gk); Py_DECREF(times);
    return NULL;
}

static PyObject *p11_max1(PyObject *x);
static int p11_check_game_over(PyObject *game);

/* deck_weight(self, key) -> int */
static PyObject *
p11_deck_weight(PyObject *game, PyObject *key)
{
    PyObject *assets = g(game, s_assets_k);
    if (!assets) return NULL;
    PyObject *charfn = PyObject_GetAttrString(assets, "char");
    if (!charfn) { Py_DECREF(assets); return NULL; }
    PyObject *info = PyObject_CallFunctionObjArgs(charfn, key, NULL);
    Py_DECREF(charfn);
    if (!info) { Py_DECREF(assets); return NULL; }
    PyObject *stars_o = PyDict_GetItemString(info, "stars");
    long stars = 0;
    if (stars_o) {
        PyObject *si = p11_int_obj(stars_o);
        if (!si) { Py_DECREF(info); Py_DECREF(assets); return NULL; }
        stars = PyLong_AsLong(si);
        Py_DECREF(si);
        if (stars == -1 && PyErr_Occurred()) { Py_DECREF(info); Py_DECREF(assets); return NULL; }
    }
    PyObject *variant = PyObject_GetAttrString(game, "variant");
    if (!variant) { Py_DECREF(info); Py_DECREF(assets); return NULL; }
    PyObject *kit = NULL;
    if (stars == 4) {
        PyObject *kitfn = PyObject_GetAttrString(assets, "kit");
        if (!kitfn) goto dw_fail;
        kit = PyObject_CallFunctionObjArgs(kitfn, key, NULL);
        Py_DECREF(kitfn);
        if (!kit) goto dw_fail;
        PyObject *skills = PyDict_GetItemString(kit, "skills");
        int has = 0;
        if (skills) { has = PyObject_IsTrue(skills); if (has < 0) goto dw_fail; }
        if (!has) {
            PyObject *w = PyObject_GetAttrString(variant, "blank4_weight");
            if (!w) goto dw_fail;
            Py_DECREF(kit); Py_DECREF(variant); Py_DECREF(info); Py_DECREF(assets);
            PyObject *r = p11_max1(w);
            Py_DECREF(w);
            return r;
        }
        Py_CLEAR(kit);
    }
    if (stars == 5) {
        PyObject *w = PyObject_GetAttrString(variant, "s5_weight");
        if (!w) goto dw_fail;
        Py_DECREF(variant); Py_DECREF(info); Py_DECREF(assets);
        PyObject *r = p11_max1(w);
        Py_DECREF(w);
        return r;
    }
    Py_DECREF(variant); Py_DECREF(info); Py_DECREF(assets);
    return PyLong_FromLong(1);
dw_fail:
    Py_XDECREF(kit); Py_XDECREF(variant); Py_DECREF(info); Py_DECREF(assets);
    return NULL;
}

/* max(1, x) 保类型 */
static PyObject *
p11_max1(PyObject *x)
{
    int lt = PyObject_RichCompareBool(x, m_one, Py_LT);
    if (lt < 0) return NULL;
    if (lt) return PyLong_FromLong(1);
    return Py_NewRef(x);
}

/* _gain_energy(self, team, card, amount) */
static int
p11_gain_energy(PyObject *game, PyObject *team, PyObject *card, PyObject *amount)
{
    if (!amount) return 0;
    int z = PyObject_RichCompareBool(amount, m_zero, Py_EQ);
    if (z < 0) return -1;
    if (z) return 0;
    PyObject *mode = gm_energy_mode(game, (PyObject *const[]){card}, 1, NULL);
    if (!mode) return -1;
    int skip = p11_obj_eq_cstr(mode, "none") || p11_obj_eq_cstr(mode, "charge");
    Py_DECREF(mode);
    if (skip) return 0;
    PyObject *spark = p11_team_effect_sum(team, "SPARK");
    if (!spark) return -1;
    PyObject *c005 = PyFloat_FromDouble(0.05);
    if (!c005) { Py_DECREF(spark); return -1; }
    PyObject *prod0 = PyNumber_Multiply(c005, spark);
    Py_DECREF(c005); Py_DECREF(spark);
    if (!prod0) return -1;
    PyObject *mult = PyNumber_Add(m_one, prod0);
    Py_DECREF(prod0);
    if (!mult) return -1;
    PyObject *e = g(card, k_energy);
    if (!e) { Py_DECREF(mult); return -1; }
    PyObject *add = PyNumber_Multiply(amount, mult);
    Py_DECREF(mult);
    if (!add) { Py_DECREF(e); return -1; }
    PyObject *newv = PyNumber_Add(e, add);
    Py_DECREF(e); Py_DECREF(add);
    if (!newv) return -1;
    long cap = 100;
    if (energy_cap_impl(game, card, &cap) < 0) { Py_DECREF(newv); return -1; }
    PyObject *capobj = PyLong_FromLong(cap);
    if (!capobj) { Py_DECREF(newv); return -1; }
    int lt = PyObject_RichCompareBool(newv, capobj, Py_LT);
    if (lt < 0) { Py_DECREF(capobj); Py_DECREF(newv); return -1; }
    PyObject *res = lt ? Py_NewRef(newv) : capobj;
    if (lt) Py_DECREF(capobj); else Py_DECREF(newv);
    if (PyObject_SetAttr(card, k_energy, res) < 0) { Py_DECREF(res); return -1; }
    Py_DECREF(res);
    return 0;
}

/* current_round(self) -> int */
static PyObject *
p11_current_round(PyObject *game)
{
    PyObject *clock = g(game, s_av_clock);
    if (!clock) return NULL;
    PyObject *hundred = PyLong_FromLong(100);
    if (!hundred) { Py_DECREF(clock); return NULL; }
    PyObject *fd = PyNumber_FloorDivide(clock, hundred);
    Py_DECREF(hundred); Py_DECREF(clock);
    if (!fd) return NULL;
    PyObject *s = PyNumber_Add(fd, f_eps);
    Py_DECREF(fd);
    if (!s) return NULL;
    PyObject *r = PyNumber_Long(s);
    Py_DECREF(s);
    return r;
}

static PyObject *
p11_team_alive(PyObject *team)
{
    return g(team, k_alive);
}

static PyObject *
p11_run_impl(PyObject *game, PyObject *team, PyObject *caster, PyObject *impl,
             PyObject *targets, PyObject *args_list, PyObject *kind,
             PyObject *skill_def, PyObject *extra_bonus, PyObject *inputs_extra, PyObject *digit_bonus)
{
    PyObject *av[10] = {team, caster, impl, targets, args_list, kind, skill_def,
                        extra_bonus, inputs_extra, digit_bonus};
    return gm_run_impl(game, av, 10, NULL);
}

static int
p11_filter_out_key_inplace(PyObject *lst, const char *badkey)
{
    if (!PyList_Check(lst)) return 0;
    Py_ssize_t n = PyList_GET_SIZE(lst);
    PyObject *nl = PyList_New(0);
    if (!nl) return -1;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *x = PyList_GET_ITEM(lst, i);
        PyObject *xk = g(x, k_key);
        if (!xk) { Py_DECREF(nl); return -1; }
        int eq = p11_obj_eq_cstr(xk, badkey);
        Py_DECREF(xk);
        if (!eq) {
            if (PyList_Append(nl, x) < 0) { Py_DECREF(nl); return -1; }
        }
    }
    int rc = PyList_SetSlice(lst, 0, n, nl);
    Py_DECREF(nl);
    return rc;
}

/* _try_bailu_revive(self, dead) -> bool (0/1/-1) */
static int
p11_try_bailu_revive(PyObject *game, PyObject *dead)
{
    PyObject *teams = g(game, k_teams);
    if (!teams) return -1;
    PyObject *tsnap = PySequence_List(teams);
    Py_DECREF(teams);
    if (!tsnap) return -1;
    Py_ssize_t tn = PyList_GET_SIZE(tsnap);
    for (Py_ssize_t ti = 0; ti < tn; ti++) {
        PyObject *holder = PyList_GET_ITEM(tsnap, ti);
        PyObject *hhand = g(holder, k_hand);
        if (!hhand) { Py_DECREF(tsnap); return -1; }
        PyObject *hsnap = PySequence_List(hhand);
        Py_DECREF(hhand);
        if (!hsnap) { Py_DECREF(tsnap); return -1; }
        Py_ssize_t hn = PyList_GET_SIZE(hsnap);
        for (Py_ssize_t hi = 0; hi < hn; hi++) {
            PyObject *c = PyList_GET_ITEM(hsnap, hi);
            int hp = p11_card_has_passive(game, c, "on_team_death");
            if (hp < 0) { Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            if (!hp) continue;
            long n = (dead == holder) ? 10 : 7;
            PyObject *teams2 = g(game, k_teams);
            if (!teams2) { Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            Py_ssize_t tn2 = PyObject_Length(teams2);
            for (Py_ssize_t k = 0; k < tn2; k++) {
                PyObject *t = PySequence_GetItem(teams2, k);
                if (!t) { Py_DECREF(teams2); Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
                PyObject *tkeys[3] = {k_hand, k_limbo, k_limbo_return};
                for (int a = 0; a < 3; a++) {
                    PyObject *lst = g(t, tkeys[a]);
                    if (!lst) {
                        Py_DECREF(t); Py_DECREF(teams2); Py_DECREF(hsnap); Py_DECREF(tsnap); return -1;
                    }
                    int rc = p11_filter_out_key_inplace(lst, "bailu");
                    Py_DECREF(lst);
                    if (rc < 0) {
                        Py_DECREF(t); Py_DECREF(teams2); Py_DECREF(hsnap); Py_DECREF(tsnap); return -1;
                    }
                }
                Py_DECREF(t);
            }
            Py_DECREF(teams2);
            PyObject *deck = g(game, k_deck);
            PyObject *dp = g(game, k_discard_pile);
            if (!deck || !dp) { Py_XDECREF(deck); Py_XDECREF(dp); Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            int rc = p11_filter_out_key_inplace(deck, "bailu");
            if (rc == 0) rc = p11_filter_out_key_inplace(dp, "bailu");
            Py_DECREF(deck); Py_DECREF(dp);
            if (rc < 0) { Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            if (PyObject_SetAttr(dead, k_alive, Py_True) < 0) { Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            PyObject *av = PyObject_CallMethod(dead, "action_value", NULL);
            if (!av) { Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            if (PyObject_SetAttr(dead, k_av, av) < 0) { Py_DECREF(av); Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            Py_DECREF(av);
            PyObject *nobj = PyLong_FromLong(n);
            PyObject *gained = draw_cards_impl(game, dead, nobj, 0);
            Py_DECREF(nobj);
            if (!gained) { Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            Py_DECREF(gained);
            PyObject *hname = g(holder, k_name), *dname = g(dead, k_name);
            if (!hname || !dname) { Py_XDECREF(hname); Py_XDECREF(dname); Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xE2\x9C\xA8 白露在 ") < 0 || p11_add(&msg, hname) < 0 ||
                acc_cstr(&msg, " 手牌中触发：复活 ") < 0 || p11_add(&msg, dname) < 0 ||
                acc_cstr(&msg, "（获得 ") < 0 || acc_ll(&msg, n) < 0 ||
                acc_cstr(&msg, " 张牌），白露移出游戏") < 0) {
                Py_XDECREF(msg); Py_DECREF(hname); Py_DECREF(dname); Py_DECREF(hsnap); Py_DECREF(tsnap); return -1;
            }
            Py_DECREF(hname); Py_DECREF(dname);
            if (say_and_free(game, msg) < 0) { Py_DECREF(hsnap); Py_DECREF(tsnap); return -1; }
            Py_DECREF(hsnap); Py_DECREF(tsnap);
            return 1;
        }
        Py_DECREF(hsnap);
    }
    Py_DECREF(tsnap);
    return 0;
}

/* _checs_game_over(self) */
static int
p11_check_game_over(PyObject *game)
{
    PyObject *teams = g(game, k_teams);
    if (!teams) return -1;
    PyObject *seq = PySequence_Fast(teams, "teams");
    Py_DECREF(teams);
    if (!seq) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject *alive = PyList_New(0);
    if (!alive) { Py_DECREF(seq); return -1; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PySequence_Fast_GET_ITEM(seq, i);
        PyObject *av = g(t, k_alive);
        if (!av) { Py_DECREF(alive); Py_DECREF(seq); return -1; }
        int b = PyObject_IsTrue(av);
        Py_DECREF(av);
        if (b < 0) { Py_DECREF(alive); Py_DECREF(seq); return -1; }
        if (b) { if (PyList_Append(alive, t) < 0) { Py_DECREF(alive); Py_DECREF(seq); return -1; } }
    }
    Py_DECREF(seq);
    if (PyList_GET_SIZE(alive) <= 1) {
        if (PyObject_SetAttr(game, s_game_over, Py_True) < 0) { Py_DECREF(alive); return -1; }
        PyObject *winner = PyList_GET_SIZE(alive) == 1 ? Py_NewRef(PyList_GET_ITEM(alive, 0)) : Py_NewRef(Py_None);
        int rc = PyObject_SetAttr(game, k_winner, winner);
        Py_DECREF(winner);
        Py_DECREF(alive);
        return rc;
    }
    Py_DECREF(alive);
    return 0;
}

static int
p11_list_clear(PyObject *lst)
{
    if (PyList_Check(lst)) return PyList_SetSlice(lst, 0, PyList_GET_SIZE(lst), NULL);
    PyObject *r = PyObject_CallMethod(lst, "clear", NULL);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

/* _gilgamesh_on_death(self, dead, removed_cards) */
static int
p11_gilgamesh_on_death(PyObject *game, PyObject *dead, PyObject *removed_cards)
{
    PyObject *dhand = g(dead, k_hand);
    if (!dhand) return -1;
    PyObject *pool = PySequence_List(dhand);
    if (!pool) { Py_DECREF(dhand); return -1; }
    if (removed_cards && removed_cards != Py_None) {
        int tr = PyObject_IsTrue(removed_cards);
        if (tr < 0) { Py_DECREF(pool); Py_DECREF(dhand); return -1; }
        if (tr) {
            PyObject *dp = g(game, k_discard_pile);
            if (!dp) { Py_DECREF(pool); Py_DECREF(dhand); return -1; }
            PyObject *rseq = PySequence_Fast(removed_cards, "removed_cards");
            if (!rseq) { Py_DECREF(dp); Py_DECREF(pool); Py_DECREF(dhand); return -1; }
            Py_ssize_t rn = PySequence_Fast_GET_SIZE(rseq);
            for (Py_ssize_t i = 0; i < rn; i++) {
                PyObject *c = PySequence_Fast_GET_ITEM(rseq, i);
                int has = list_contains_impl(dp, c);
                if (has < 0) { Py_DECREF(rseq); Py_DECREF(dp); Py_DECREF(pool); Py_DECREF(dhand); return -1; }
                if (has) { if (PyList_Append(pool, c) < 0) { Py_DECREF(rseq); Py_DECREF(dp); Py_DECREF(pool); Py_DECREF(dhand); return -1; } }
            }
            Py_DECREF(rseq); Py_DECREF(dp);
        }
    }
    Py_ssize_t pn = PyList_GET_SIZE(pool);
    if (pn == 0) { Py_DECREF(pool); Py_DECREF(dhand); return 0; }
    long long k = (long long)pn / 5;
    if (k <= 0) { Py_DECREF(pool); Py_DECREF(dhand); return 0; }
    PyObject *teams = g(game, k_teams);
    if (!teams) { Py_DECREF(pool); Py_DECREF(dhand); return -1; }
    PyObject *tseq = PySequence_Fast(teams, "teams");
    Py_DECREF(teams);
    if (!tseq) { Py_DECREF(pool); Py_DECREF(dhand); return -1; }
    Py_ssize_t tn = PySequence_Fast_GET_SIZE(tseq);
    int rc = 0;
    for (Py_ssize_t ti = 0; ti < tn; ti++) {
        PyObject *holder = PySequence_Fast_GET_ITEM(tseq, ti);
        if (holder == dead) continue;
        PyObject *al = g(holder, k_alive);
        if (!al) { rc = -1; break; }
        int alive = PyObject_IsTrue(al);
        Py_DECREF(al);
        if (alive < 0) { rc = -1; break; }
        if (!alive) continue;
        PyObject *hhand = g(holder, k_hand);
        if (!hhand) { rc = -1; break; }
        int found = 0;
        Py_ssize_t hn = PyObject_Length(hhand);
        if (hn < 0) { Py_DECREF(hhand); rc = -1; break; }
        for (Py_ssize_t hi = 0; hi < hn && !found; hi++) {
            PyObject *c = PySequence_GetItem(hhand, hi);
            if (!c) { rc = -1; break; }
            PyObject *ck = g(c, k_key);
            if (!ck) { Py_DECREF(c); rc = -1; break; }
            int isg = p11_obj_eq_cstr(ck, "gilgamesh");
            Py_DECREF(ck);
            if (isg) {
                int hp = p11_card_has_passive(game, c, "on_any_death");
                if (hp < 0) { Py_DECREF(c); rc = -1; break; }
                if (hp) found = 1;
            }
            Py_DECREF(c);
        }
        Py_DECREF(hhand);
        if (rc < 0) break;
        if (!found) continue;
        PyObject *avail = PyList_New(0);
        if (!avail) { rc = -1; break; }
        Py_ssize_t avail_bad = 0;
        for (Py_ssize_t pi = 0; pi < pn; pi++) {
            PyObject *c = PyList_GET_ITEM(pool, pi);
            int in_hand = list_contains_impl(dhand, c);
            if (in_hand < 0) { avail_bad = 1; break; }
            int in_dp = 0;
            if (!in_hand) {
                PyObject *dp = g(game, k_discard_pile);
                if (!dp) { avail_bad = 1; break; }
                in_dp = list_contains_impl(dp, c);
                Py_DECREF(dp);
                if (in_dp < 0) { avail_bad = 1; break; }
            }
            if (in_hand || in_dp) {
                if (PyList_Append(avail, c) < 0) { avail_bad = 1; break; }
            }
        }
        if (avail_bad) { Py_DECREF(avail); rc = -1; break; }
        Py_ssize_t an = PyList_GET_SIZE(avail);
        if (an == 0) { Py_DECREF(avail); break; }
        long long take = k < (long long)an ? k : (long long)an;
        PyObject *rng = PyObject_GetAttrString(game, "rng");
        if (!rng) { Py_DECREF(avail); rc = -1; break; }
        PyObject *taken = PyLong_FromLongLong(take);
        PyObject *pick = taken ? PyObject_CallMethod(rng, "sample", "OO", avail, taken) : NULL;
        Py_XDECREF(taken); Py_DECREF(rng); Py_DECREF(avail);
        if (!pick) { rc = -1; break; }
        PyObject *got = PyList_New(0);
        if (!got) { Py_DECREF(pick); rc = -1; break; }
        PyObject *hhand2 = g(holder, k_hand);
        if (!hhand2) { Py_DECREF(got); Py_DECREF(pick); rc = -1; break; }
        Py_ssize_t kn = PyObject_Length(pick);
        for (Py_ssize_t pi = 0; pi < kn; pi++) {
            PyObject *c = PySequence_GetItem(pick, pi);
            if (!c) { rc = -1; break; }
            int in_hand = list_contains_impl(dhand, c);
            if (in_hand < 0) { Py_DECREF(c); rc = -1; break; }
            if (in_hand) {
                if (py_list_remove(dhand, c) < 0) { Py_DECREF(c); rc = -1; break; }
            } else {
                PyObject *dp = g(game, k_discard_pile);
                if (!dp) { Py_DECREF(c); rc = -1; break; }
                int in_dp = list_contains_impl(dp, c);
                if (in_dp < 0) { Py_DECREF(dp); Py_DECREF(c); rc = -1; break; }
                if (in_dp) {
                    if (py_list_remove(dp, c) < 0) { Py_DECREF(dp); Py_DECREF(c); rc = -1; break; }
                }
                Py_DECREF(dp);
            }
            if (PyList_Append(hhand2, c) < 0 || PyList_Append(got, c) < 0) { Py_DECREF(c); rc = -1; break; }
            Py_DECREF(c);
        }
        Py_DECREF(hhand2); Py_DECREF(pick);
        if (rc < 0) { Py_DECREF(got); break; }
        if (PyList_GET_SIZE(got) > 0) {
            PyObject *gr = on_team_gain_cards_impl(game, holder, got);
            if (!gr) { Py_DECREF(got); rc = -1; break; }
            Py_DECREF(gr);
            PyObject *dname = g(dead, k_name);
            if (!dname) { Py_DECREF(got); rc = -1; break; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xF0\x9F\x91\x91 吉尔伽美什从 ") < 0 || p11_add(&msg, dname) < 0 ||
                acc_cstr(&msg, " 的遗牌中随机获取 ") < 0 || acc_ll(&msg, (long long)PyList_GET_SIZE(got)) < 0 ||
                acc_cstr(&msg, " 张（20%）") < 0) {
                Py_XDECREF(msg); Py_DECREF(dname); Py_DECREF(got); rc = -1; break;
            }
            Py_DECREF(dname);
            if (say_and_free(game, msg) < 0) { Py_DECREF(got); rc = -1; break; }
        }
        Py_DECREF(got);
    }
    Py_DECREF(tseq); Py_DECREF(pool); Py_DECREF(dhand);
    return rc;
}

/* _handle_death(self, tgt, killer_team=None, killer_card=None, removed_cards=None) */
static int
p11_handle_death(PyObject *game, PyObject *tgt, PyObject *killer_team,
                 PyObject *killer_card, PyObject *removed_cards)
{
    PyObject *al = g(tgt, k_alive);
    if (!al) return -1;
    int alive = PyObject_IsTrue(al);
    Py_DECREF(al);
    if (alive < 0) return -1;
    if (!alive) return 0;
    int br = p11_try_bailu_revive(game, tgt);
    if (br < 0) return -1;
    if (br) return 0;
    /* 不死徒：复活一次 */
    if (removed_cards && removed_cards != Py_None) {
        int tr = PyObject_IsTrue(removed_cards);
        if (tr < 0) return -1;
        if (tr) {
            PyObject *rseq = PySequence_Fast(removed_cards, "removed_cards");
            if (!rseq) return -1;
            Py_ssize_t rn = PySequence_Fast_GET_SIZE(rseq);
            for (Py_ssize_t i = 0; i < rn; i++) {
                PyObject *c = PySequence_Fast_GET_ITEM(rseq, i);
                PyObject *kit = kit_of(game, c);
                if (!kit) { Py_DECREF(rseq); return -1; }
                int has_revive = 0;
                PyObject *rev = NULL;
                if (kit != Py_None && PyDict_Check(kit)) {
                    rev = PyDict_GetItemString(kit, "revive");
                    if (rev) {
                        has_revive = PyObject_IsTrue(rev);
                        if (has_revive < 0) { Py_DECREF(kit); Py_DECREF(rseq); return -1; }
                    }
                }
                Py_DECREF(kit);
                if (!has_revive) continue;
                PyObject *mem = g(c, k_mem);
                if (!mem) { Py_DECREF(rseq); return -1; }
                PyObject *m0 = PyObject_GetItem(mem, m_zero);
                if (!m0) { Py_DECREF(mem); Py_DECREF(rseq); return -1; }
                int eq0 = PyObject_RichCompareBool(m0, m_zero, Py_EQ);
                Py_DECREF(m0);
                if (eq0 < 0) { Py_DECREF(mem); Py_DECREF(rseq); return -1; }
                if (!eq0) { Py_DECREF(mem); continue; }
                if (PyObject_SetItem(mem, m_zero, m_one) < 0) { Py_DECREF(mem); Py_DECREF(rseq); return -1; }
                Py_DECREF(mem);
                PyObject *dp = g(game, k_discard_pile);
                if (!dp) { Py_DECREF(rseq); return -1; }
                int in_dp = list_contains_impl(dp, c);
                if (in_dp < 0) { Py_DECREF(dp); Py_DECREF(rseq); return -1; }
                if (in_dp) {
                    if (py_list_remove(dp, c) < 0) { Py_DECREF(dp); Py_DECREF(rseq); return -1; }
                }
                Py_DECREF(dp);
                PyObject *thand = g(tgt, k_hand);
                if (!thand) { Py_DECREF(rseq); return -1; }
                int ap = PyList_Append(thand, c);
                Py_DECREF(thand);
                if (ap < 0) { Py_DECREF(rseq); return -1; }
                PyObject *rn_o = p11_int_obj(rev);
                if (!rn_o) { Py_DECREF(rseq); return -1; }
                PyObject *gained = draw_cards_impl(game, tgt, rn_o, 0);
                Py_DECREF(rn_o);
                if (!gained) { Py_DECREF(rseq); return -1; }
                Py_DECREF(gained);
                PyObject *tn = g(tgt, k_name), *cn = g(c, k_name);
                if (!tn || !cn) { Py_XDECREF(tn); Py_XDECREF(cn); Py_DECREF(rseq); return -1; }
                PyObject *msg = NULL;
                if (acc_cstr(&msg, "  \xE2\x99\xBB ") < 0 || p11_add(&msg, tn) < 0 ||
                    acc_cstr(&msg, " 的 ") < 0 || p11_add(&msg, cn) < 0 ||
                    acc_cstr(&msg, " 触发「复活」！") < 0) {
                    Py_XDECREF(msg); Py_DECREF(tn); Py_DECREF(cn); Py_DECREF(rseq); return -1;
                }
                Py_DECREF(tn); Py_DECREF(cn); Py_DECREF(rseq);
                if (say_and_free(game, msg) < 0) return -1;
                return 0;
            }
            Py_DECREF(rseq);
        }
    }
    if (p11_gilgamesh_on_death(game, tgt, removed_cards) < 0) return -1;
    /* 正常死亡 */
    if (PyObject_SetAttr(tgt, k_alive, Py_False) < 0) return -1;
    {
        PyObject *thand = g(tgt, k_hand);
        PyObject *deck = g(game, k_deck);
        if (!thand || !deck) { Py_XDECREF(thand); Py_XDECREF(deck); return -1; }
        Py_ssize_t hn = PyObject_Length(thand);
        if (hn < 0) { Py_DECREF(thand); Py_DECREF(deck); return -1; }
        for (Py_ssize_t i = 0; i < hn; i++) {
            PyObject *c = PySequence_GetItem(thand, i);
            if (!c) { Py_DECREF(thand); Py_DECREF(deck); return -1; }
            int rc;
            if (PyList_Check(deck)) rc = PyList_Insert(deck, 0, c);
            else { PyObject *rr = PyObject_CallMethod(deck, "insert", "iO", 0, c); rc = rr ? 0 : -1; Py_XDECREF(rr); }
            Py_DECREF(c);
            if (rc < 0) { Py_DECREF(thand); Py_DECREF(deck); return -1; }
        }
        Py_DECREF(deck);
        if (p11_list_clear(thand) < 0) { Py_DECREF(thand); return -1; }
        Py_DECREF(thand);
        const char *attrs[2] = {"shields", "effects"};
        for (int a = 0; a < 2; a++) {
            PyObject *lst = PyObject_GetAttrString(tgt, attrs[a]);
            if (!lst) return -1;
            int rc = p11_list_clear(lst);
            Py_DECREF(lst);
            if (rc < 0) return -1;
        }
        PyObject *tn = g(tgt, k_name);
        if (!tn) return -1;
        PyObject *msg = NULL;
        if (acc_cstr(&msg, "\xF0\x9F\x92\x80 ") < 0 || p11_add(&msg, tn) < 0 ||
            acc_cstr(&msg, " 手牌归零，阵亡！") < 0) { Py_XDECREF(msg); Py_DECREF(tn); return -1; }
        Py_DECREF(tn);
        if (say_and_free(game, msg) < 0) return -1;
    }
    if (killer_team && killer_team != Py_None) {
        PyObject *kal = g(killer_team, k_alive);
        if (!kal) return -1;
        int kalive = PyObject_IsTrue(kal);
        Py_DECREF(kal);
        if (kalive < 0) return -1;
        if (kalive) {
            PyObject *kh = g(killer_team, k_hand);
            if (!kh) return -1;
            PyObject *ksnap = PySequence_List(kh);
            Py_DECREF(kh);
            if (!ksnap) return -1;
            Py_ssize_t kn = PyList_GET_SIZE(ksnap);
            for (Py_ssize_t i = 0; i < kn; i++) {
                PyObject *c = PyList_GET_ITEM(ksnap, i);
                PyObject *kit = kit_of(game, c);
                if (!kit) { Py_DECREF(ksnap); return -1; }
                PyObject *passives = NULL;
                if (kit != Py_None && PyDict_Check(kit)) {
                    PyObject *pv = PyDict_GetItemString(kit, "passives");
                    if (pv) passives = PySequence_Fast(pv, "passives");
                }
                if (!passives) {
                    PyObject *empty = PyList_New(0);
                    passives = empty;
                }
                Py_DECREF(kit);
                if (!passives) { Py_DECREF(ksnap); return -1; }
                Py_ssize_t pn = PySequence_Fast_GET_SIZE(passives);
                for (Py_ssize_t pi = 0; pi < pn; pi++) {
                    PyObject *p = PySequence_Fast_GET_ITEM(passives, pi);
                    PyObject *trig = PyDict_GetItemString(p, "trigger");
                    int is_ok = trig ? p11_obj_eq_cstr(trig, "on_kill") : 0;
                    if (!is_ok) continue;
                    PyObject *impl = PyDict_GetItemString(p, "impl");
                    if (!impl) { PyErr_SetString(PyExc_KeyError, "impl"); Py_DECREF(passives); Py_DECREF(ksnap); return -1; }
                    PyObject *empty = PyList_New(0);
                    PyObject *argl = PyList_New(1);
                    PyObject *flag = PyLong_FromLong(c == killer_card ? 1 : 0);
                    if (!empty || !argl || !flag) { Py_XDECREF(empty); Py_XDECREF(argl); Py_XDECREF(flag); Py_DECREF(passives); Py_DECREF(ksnap); return -1; }
                    PyList_SET_ITEM(argl, 0, flag);
                    PyObject *res = p11_run_impl(game, killer_team, c, impl, empty, argl, s_passive_kind,
                                                 Py_None, m_zero, Py_None, m_zero);
                    Py_DECREF(empty); Py_DECREF(argl);
                    if (!res) { Py_DECREF(passives); Py_DECREF(ksnap); return -1; }
                    Py_DECREF(res);
                }
                Py_DECREF(passives);
            }
            Py_DECREF(ksnap);
            /* 流萤 4.2 强化 */
            if (killer_card && killer_card != Py_None) {
                int is_ff = p11_attr_eq_cstr(killer_card, k_key, "firefly");
                if (is_ff < 0) return -1;
                if (is_ff) {
                    PyObject *effs = g(killer_team, k_effects);
                    if (!effs) return -1;
                    PyObject *bf0 = NULL;
                    Py_ssize_t en = PyObject_Length(effs);
                    if (en < 0) { Py_DECREF(effs); return -1; }
                    for (Py_ssize_t i = 0; i < en; i++) {
                        PyObject *e = PySequence_GetItem(effs, i);
                        if (!e) { Py_DECREF(effs); return -1; }
                        int isbf = p11_attr_eq_cstr(e, k_key, "BURN_FULL");
                        if (isbf < 0) { Py_DECREF(e); Py_DECREF(effs); return -1; }
                        if (isbf) { bf0 = e; break; }
                        Py_DECREF(e);
                    }
                    Py_DECREF(effs);
                    PyObject *mem = g(killer_card, k_mem);
                    if (!mem) { Py_XDECREF(bf0); return -1; }
                    PyObject *one_idx = PyLong_FromLong(1);
                    PyObject *used = one_idx ? PyObject_GetItem(mem, one_idx) : NULL;
                    Py_DECREF(one_idx);
                    if (!used) { Py_DECREF(mem); Py_XDECREF(bf0); return -1; }
                    int cond = 0;
                    if (bf0) {
                        PyObject *avl = g(bf0, k_av_left);
                        if (!avl) { Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                        int avt = PyObject_IsTrue(avl);
                        Py_DECREF(avl);
                        if (avt < 0) { Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                        if (avt) {
                            int lt = PyObject_RichCompareBool(used, m_three, Py_LT);
                            if (lt < 0) { Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                            if (lt) cond = 1;
                        }
                    }
                    if (cond) {
                        PyObject *avl = g(bf0, k_av_left);
                        if (!avl) { Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                        PyObject *c13 = PyFloat_FromDouble(1.3);
                        PyObject *nav = c13 ? PyNumber_Multiply(avl, c13) : NULL;
                        Py_DECREF(c13); Py_DECREF(avl);
                        if (!nav) { Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                        if (PyObject_SetAttr(bf0, k_av_left, nav) < 0) { Py_DECREF(nav); Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                        Py_DECREF(nav);
                        PyObject *nu = PyNumber_Add(used, m_one);
                        if (!nu) { Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                        PyObject *idx1 = PyLong_FromLong(1);
                        int rcset = idx1 ? PyObject_SetItem(mem, idx1, nu) : -1;
                        Py_XDECREF(idx1); Py_DECREF(nu);
                        if (rcset < 0) { Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                        PyObject *msg = NULL;
                        if (acc_cstr(&msg, "  \xF0\x9F\x94\xA5 完全燃烧延长 30%") < 0) {
                            Py_XDECREF(msg); Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1;
                        }
                        if (say_and_free(game, msg) < 0) { Py_DECREF(used); Py_DECREF(mem); Py_DECREF(bf0); return -1; }
                    }
                    Py_DECREF(used); Py_DECREF(mem); Py_XDECREF(bf0);
                }
            }
            /* 狼尊完全体 */
            {
                PyObject *effs = g(killer_team, k_effects);
                if (!effs) return -1;
                PyObject *seq = PySequence_Fast(effs, "effects");
                Py_DECREF(effs);
                if (!seq) return -1;
                Py_ssize_t en = PySequence_Fast_GET_SIZE(seq);
                for (Py_ssize_t i = 0; i < en; i++) {
                    PyObject *e = PySequence_Fast_GET_ITEM(seq, i);
                    int isf = p11_attr_eq_cstr(e, k_key, "FORM");
                    if (isf < 0) { Py_DECREF(seq); return -1; }
                    if (!isf) continue;
                    PyObject *dat = g(e, k_data);
                    if (!dat) { Py_DECREF(seq); return -1; }
                    int ge = PyObject_RichCompareBool(dat, m_one, Py_GE);
                    Py_DECREF(dat);
                    if (ge < 0) { Py_DECREF(seq); return -1; }
                    if (!ge) continue;
                    PyObject *dur = g(e, k_duration);
                    if (!dur) { Py_DECREF(seq); return -1; }
                    PyObject *nd = PyNumber_Add(dur, m_one);
                    Py_DECREF(dur);
                    if (!nd) { Py_DECREF(seq); return -1; }
                    if (PyObject_SetAttr(e, k_duration, nd) < 0) { Py_DECREF(nd); Py_DECREF(seq); return -1; }
                    Py_DECREF(nd);
                    PyObject *msg = NULL;
                    if (acc_cstr(&msg, "  \xE2\x9A\xA1 完全体形态时长 +1 回合") < 0) { Py_XDECREF(msg); Py_DECREF(seq); return -1; }
                    if (say_and_free(game, msg) < 0) { Py_DECREF(seq); return -1; }
                }
                Py_DECREF(seq);
            }
        }
    }
    /* 绝命对峙结算 */
    {
        PyObject *duel = g(game, k_duel);
        if (!duel) return -1;
        if (duel != Py_None) {
            int dtr = PyObject_IsTrue(duel);
            if (dtr < 0) { Py_DECREF(duel); return -1; }
            if (dtr) {
                PyObject *da = PyDict_GetItemString(duel, "a");
                PyObject *db = PyDict_GetItemString(duel, "b");
                if (!da || !db) { Py_DECREF(duel); PyErr_SetString(PyExc_KeyError, "duel"); return -1; }
                PyObject *tid = g(tgt, k_tid);
                if (!tid) { Py_DECREF(duel); return -1; }
                int isa_d = PyObject_RichCompareBool(tid, da, Py_EQ);
                int isb_d = isa_d < 0 ? -1 : PyObject_RichCompareBool(tid, db, Py_EQ);
                if (isa_d < 0 || isb_d < 0) { Py_DECREF(tid); Py_DECREF(duel); return -1; }
                if (isa_d || isb_d) {
                    PyObject *other_tid = Py_NewRef(isa_d ? db : da);
                    PyObject *winner = team_by_tid_impl(game, other_tid);
                    Py_DECREF(other_tid);
                    if (!winner) { Py_DECREF(tid); Py_DECREF(duel); return -1; }
                    PyObject *duo[2] = {Py_NewRef(da), Py_NewRef(db)};
                    for (int di = 0; di < 2; di++) {
                        PyObject *tm = team_by_tid_impl(game, duo[di]);
                        Py_DECREF(duo[di]);
                        if (!tm) { Py_DECREF(winner); Py_DECREF(tid); Py_DECREF(duel); return -1; }
                        if (tm != Py_None) {
                            if (p11_team_clear_effects(tm, "DUEL") < 0) { Py_DECREF(tm); Py_DECREF(winner); Py_DECREF(tid); Py_DECREF(duel); return -1; }
                        }
                        Py_DECREF(tm);
                    }
                    if (PyObject_SetAttr(game, k_duel, Py_None) < 0) { Py_DECREF(winner); Py_DECREF(tid); Py_DECREF(duel); return -1; }
                    Py_DECREF(duel);
                    if (winner != Py_None) {
                        PyObject *wal = g(winner, k_alive);
                        if (!wal) { Py_DECREF(winner); Py_DECREF(tid); return -1; }
                        int walive = PyObject_IsTrue(wal);
                        Py_DECREF(wal);
                        if (walive < 0) { Py_DECREF(winner); Py_DECREF(tid); return -1; }
                        if (walive) {
                            PyObject *weffs = g(winner, k_effects);
                            if (!weffs) { Py_DECREF(winner); Py_DECREF(tid); return -1; }
                            PyObject *wseq = PySequence_Fast(weffs, "effects");
                            Py_DECREF(weffs);
                            if (!wseq) { Py_DECREF(winner); Py_DECREF(tid); return -1; }
                            long long cnt = 0;
                            Py_ssize_t wn = PySequence_Fast_GET_SIZE(wseq);
                            for (Py_ssize_t i = 0; i < wn; i++) {
                                PyObject *e = PySequence_Fast_GET_ITEM(wseq, i);
                                PyObject *ek = g(e, k_key);
                                if (!ek) { Py_DECREF(wseq); Py_DECREF(winner); Py_DECREF(tid); return -1; }
                                int isd = p11_obj_eq_cstr(ek, "DMG_UP");
                                Py_DECREF(ek);
                                if (!isd) continue;
                                PyObject *ex = g(e, k_extra);
                                if (!ex) { Py_DECREF(wseq); Py_DECREF(winner); Py_DECREF(tid); return -1; }
                                PyObject *dw = PyDict_GetItemString(ex, "duel_win");
                                Py_DECREF(ex);
                                if (dw) {
                                    int t = PyObject_IsTrue(dw);
                                    if (t < 0) { Py_DECREF(wseq); Py_DECREF(winner); Py_DECREF(tid); return -1; }
                                    if (t) cnt++;
                                }
                            }
                            Py_DECREF(wseq);
                            if (cnt < 3) {
                                PyObject *kstr = p11_str("DMG_UP");
                                PyObject *fifteen = PyLong_FromLong(15);
                                PyObject *n1 = PyLong_FromLong(-1);
                                PyObject *eff = (kstr && fifteen && n1) ?
                                    add_effect_impl(game, winner, kstr, fifteen, m_zero, n1, n1) : NULL;
                                Py_XDECREF(kstr); Py_XDECREF(fifteen); Py_XDECREF(n1);
                                if (!eff) { Py_DECREF(winner); Py_DECREF(tid); return -1; }
                                if (eff != Py_None) {
                                    PyObject *ex = g(eff, k_extra);
                                    if (!ex) { Py_DECREF(eff); Py_DECREF(winner); Py_DECREF(tid); return -1; }
                                    int rc = PyDict_SetItemString(ex, "duel_win", Py_True);
                                    Py_DECREF(ex);
                                    if (rc < 0) { Py_DECREF(eff); Py_DECREF(winner); Py_DECREF(tid); return -1; }
                                }
                                Py_DECREF(eff);
                            }
                            PyObject *wname = g(winner, k_name);
                            if (!wname) { Py_DECREF(winner); Py_DECREF(tid); return -1; }
                            PyObject *msg = NULL;
                            if (acc_cstr(&msg, "  \xE2\x9A\x94 绝命对峙结束，") < 0 || p11_add(&msg, wname) < 0 ||
                                acc_cstr(&msg, " 获胜！") < 0) {
                                Py_XDECREF(msg); Py_DECREF(wname); Py_DECREF(winner); Py_DECREF(tid); return -1;
                            }
                            Py_DECREF(wname);
                            if (say_and_free(game, msg) < 0) { Py_DECREF(winner); Py_DECREF(tid); return -1; }
                        }
                    }
                    Py_DECREF(winner);
                    Py_DECREF(tid);
                    goto duel_done;
                }
                Py_DECREF(tid);
            }
        }
        Py_DECREF(duel);
    }
duel_done:
    return p11_check_game_over(game);
}

/* _mutate_hand(self, tgt, count) */
static int
p11_mutate_hand(PyObject *game, PyObject *tgt, PyObject *count_obj)
{
    PyObject *hand = g(tgt, k_hand);
    if (!hand) return -1;
    Py_ssize_t hn = PyObject_Length(hand);
    if (hn < 0) { Py_DECREF(hand); return -1; }
    long long count = 0;
    if (obj_to_ll(count_obj, &count) < 0) { Py_DECREF(hand); return -1; }
    if (count > (long long)hn) count = (long long)hn;
    PyObject *rng = PyObject_GetAttrString(game, "rng");
    PyObject *assets = g(game, s_assets_k);
    if (!rng || !assets) { Py_XDECREF(rng); Py_XDECREF(assets); Py_DECREF(hand); return -1; }
    PyObject *char_keys = PyObject_GetAttrString(assets, "char_keys");
    Py_DECREF(assets);
    if (!char_keys) { Py_DECREF(rng); Py_DECREF(hand); return -1; }
    PyObject *is_player = g(tgt, k_is_player);
    if (!is_player) { Py_DECREF(char_keys); Py_DECREF(rng); Py_DECREF(hand); return -1; }
    int player = PyObject_IsTrue(is_player);
    Py_DECREF(is_player);
    if (player < 0) { Py_DECREF(char_keys); Py_DECREF(rng); Py_DECREF(hand); return -1; }
    int rc = 0;
    for (long long k = 0; k < count; k++) {
        PyObject *old = PyObject_CallMethod(rng, "choice", "O", hand);
        if (!old) { rc = -1; break; }
        PyObject *new_key = PyObject_CallMethod(rng, "choice", "O", char_keys);
        if (!new_key) { Py_DECREF(old); rc = -1; break; }
        PyObject *new_card = PyObject_CallMethod(game, "_new_card", "O", new_key);
        Py_DECREF(new_key);
        if (!new_card) { Py_DECREF(old); rc = -1; break; }
        Py_ssize_t idx = PySequence_Index(hand, old);
        if (idx < 0) { Py_DECREF(new_card); Py_DECREF(old); rc = -1; break; }
        PyObject *idxo = PyLong_FromSsize_t(idx);
        int sr = idxo ? PyObject_SetItem(hand, idxo, new_card) : -1;
        Py_XDECREF(idxo);
        if (sr < 0) { Py_DECREF(new_card); Py_DECREF(old); rc = -1; break; }
        PyObject *applied = g(tgt, k_aura_applied);
        PyObject *ouid = g(old, k_uid);
        if (!applied || !ouid) {
            Py_XDECREF(applied); Py_XDECREF(ouid); Py_DECREF(new_card); Py_DECREF(old); rc = -1; break;
        }
        PyObject *dr = PyObject_CallMethod(applied, "discard", "O", ouid);
        Py_DECREF(applied); Py_DECREF(ouid);
        if (!dr) { Py_DECREF(new_card); Py_DECREF(old); rc = -1; break; }
        Py_DECREF(dr);
        PyObject *ar = apply_aura_impl(game, tgt, new_card);
        if (!ar) { Py_DECREF(new_card); Py_DECREF(old); rc = -1; break; }
        Py_DECREF(ar);
        if (player) {
            PyObject *nn = g(new_card, k_name);
            if (!nn) { Py_DECREF(new_card); Py_DECREF(old); rc = -1; break; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xF0\x9F\x8E\xB2 你的一张手牌被改为 ") < 0 || p11_add(&msg, nn) < 0) {
                Py_XDECREF(msg); Py_DECREF(nn); Py_DECREF(new_card); Py_DECREF(old); rc = -1; break;
            }
            Py_DECREF(nn);
            if (say_and_free(game, msg) < 0) { Py_DECREF(new_card); Py_DECREF(old); rc = -1; break; }
        }
        Py_DECREF(new_card); Py_DECREF(old);
    }
    Py_DECREF(char_keys); Py_DECREF(rng); Py_DECREF(hand);
    if (rc == 0 && count > 0) {
        PyObject *tn = g(tgt, k_name);
        if (!tn) return -1;
        PyObject *msg = NULL;
        if (acc_cstr(&msg, "  \xF0\x9F\x8E\xB2 ") < 0 || p11_add(&msg, tn) < 0 ||
            acc_cstr(&msg, " 的 ") < 0 || acc_ll(&msg, count) < 0 ||
            acc_cstr(&msg, " 张手牌被随机替换") < 0) {
            Py_XDECREF(msg); Py_DECREF(tn); return -1;
        }
        Py_DECREF(tn);
        if (say_and_free(game, msg) < 0) return -1;
    }
    return rc;
}

/* grant_extra_turn(self, team) */
static int
p11_grant_extra_turn(PyObject *game, PyObject *team)
{
    PyObject *al = g(team, k_alive);
    if (!al) return -1;
    int alive = PyObject_IsTrue(al);
    Py_DECREF(al);
    if (alive < 0) return -1;
    if (!alive) return 0;
    PyObject *et = g(team, k_extra_turns);
    if (!et) return -1;
    PyObject *net = PyNumber_Add(et, m_one);
    Py_DECREF(et);
    if (!net) return -1;
    int rc = PyObject_SetAttr(team, k_extra_turns, net);
    Py_DECREF(net);
    if (rc < 0) return -1;
    PyObject *ready = g(game, k_extra_ready);
    if (!ready) return -1;
    int has = list_contains_impl(ready, team);
    if (has < 0) { Py_DECREF(ready); return -1; }
    if (!has) rc = PyList_Append(ready, team);
    Py_DECREF(ready);
    return rc;
}

/* _save_turn_state(self, team) -> dict */
static PyObject *
p11_save_turn_state(PyObject *team)
{
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    const char *copy_attrs[3] = {"turn_skills", "turn_basics", "turn_damage"};
    for (int i = 0; i < 3; i++) {
        PyObject *v = PyObject_GetAttrString(team, copy_attrs[i]);
        if (!v) { Py_DECREF(d); return NULL; }
        if (PyDict_SetItemString(d, copy_attrs[i], v) < 0) { Py_DECREF(v); Py_DECREF(d); return NULL; }
        Py_DECREF(v);
    }
    PyObject *stolen = PyObject_GetAttrString(team, "stolen_this_turn");
    if (!stolen) { Py_DECREF(d); return NULL; }
    PyObject *sl = PySequence_List(stolen);
    Py_DECREF(stolen);
    if (!sl) { Py_DECREF(d); return NULL; }
    if (PyDict_SetItemString(d, "stolen", sl) < 0) { Py_DECREF(sl); Py_DECREF(d); return NULL; }
    Py_DECREF(sl);
    PyObject *hand = g(team, k_hand);
    if (!hand) { Py_DECREF(d); return NULL; }
    PyObject *cards = PyDict_New();
    if (!cards) { Py_DECREF(hand); Py_DECREF(d); return NULL; }
    Py_ssize_t hn = PyObject_Length(hand);
    if (hn < 0) { Py_DECREF(cards); Py_DECREF(hand); Py_DECREF(d); return NULL; }
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PySequence_GetItem(hand, i);
        if (!c) { Py_DECREF(cards); Py_DECREF(hand); Py_DECREF(d); return NULL; }
        PyObject *uid = g(c, k_uid);
        PyObject *bu = g(c, k_basic_used);
        PyObject *su = g(c, k_skill_used);
        PyObject *ac = g(c, k_action_count);
        PyObject *cd0 = g(c, k_cooldowns);
        if (!uid || !bu || !su || !ac || !cd0) {
            Py_XDECREF(uid); Py_XDECREF(bu); Py_XDECREF(su); Py_XDECREF(ac); Py_XDECREF(cd0);
            Py_DECREF(c); Py_DECREF(cards); Py_DECREF(hand); Py_DECREF(d); return NULL;
        }
        PyObject *cd = PyDict_Check(cd0) ? PyDict_Copy(cd0) : PyDict_New();
        Py_DECREF(cd0);
        if (!cd) {
            Py_DECREF(uid); Py_DECREF(bu); Py_DECREF(su); Py_DECREF(ac);
            Py_DECREF(c); Py_DECREF(cards); Py_DECREF(hand); Py_DECREF(d); return NULL;
        }
        PyObject *tup = PyTuple_Pack(4, bu, su, ac, cd);
        Py_DECREF(bu); Py_DECREF(su); Py_DECREF(ac); Py_DECREF(cd);
        if (!tup || PyDict_SetItem(cards, uid, tup) < 0) {
            Py_XDECREF(tup); Py_DECREF(uid); Py_DECREF(c); Py_DECREF(cards); Py_DECREF(hand); Py_DECREF(d); return NULL;
        }
        Py_DECREF(tup); Py_DECREF(uid); Py_DECREF(c);
    }
    Py_DECREF(hand);
    if (PyDict_SetItemString(d, "cards", cards) < 0) { Py_DECREF(cards); Py_DECREF(d); return NULL; }
    Py_DECREF(cards);
    return d;
}

/* _restore_turn_state(self, team, st) */
static int
p11_restore_turn_state(PyObject *team, PyObject *st)
{
    const char *attrs[3] = {"turn_skills", "turn_basics", "turn_damage"};
    for (int i = 0; i < 3; i++) {
        PyObject *v = PyDict_GetItemString(st, attrs[i]);
        if (!v) { PyErr_SetString(PyExc_KeyError, attrs[i]); return -1; }
        if (PyObject_SetAttrString(team, attrs[i], v) < 0) return -1;
    }
    PyObject *stolen = PyDict_GetItemString(st, "stolen");
    if (!stolen) { PyErr_SetString(PyExc_KeyError, "stolen"); return -1; }
    PyObject *sl = PySequence_List(stolen);
    if (!sl) return -1;
    int rc = PyObject_SetAttrString(team, "stolen_this_turn", sl);
    Py_DECREF(sl);
    if (rc < 0) return -1;
    PyObject *cards = PyDict_GetItemString(st, "cards");
    if (!cards) { PyErr_SetString(PyExc_KeyError, "cards"); return -1; }
    PyObject *hand = g(team, k_hand);
    if (!hand) return -1;
    Py_ssize_t hn = PyObject_Length(hand);
    if (hn < 0) { Py_DECREF(hand); return -1; }
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PySequence_GetItem(hand, i);
        if (!c) { Py_DECREF(hand); return -1; }
        PyObject *uid = g(c, k_uid);
        if (!uid) { Py_DECREF(c); Py_DECREF(hand); return -1; }
        PyObject *old = PyDict_GetItem(cards, uid); /* borrowed; get with error? use GetItemWithError */
        if (!old && PyErr_Occurred()) { Py_DECREF(uid); Py_DECREF(c); Py_DECREF(hand); return -1; }
        if (old) Py_INCREF(old);
        Py_DECREF(uid);
        if (old) {
            if (!PyTuple_Check(old) || PyTuple_GET_SIZE(old) != 4) {
                Py_DECREF(old); Py_DECREF(c); Py_DECREF(hand);
                PyErr_SetString(PyExc_ValueError, "bad saved tuple"); return -1;
            }
            PyObject *bu = PyTuple_GET_ITEM(old, 0), *su = PyTuple_GET_ITEM(old, 1),
                     *ac = PyTuple_GET_ITEM(old, 2), *cd0 = PyTuple_GET_ITEM(old, 3);
            PyObject *cd = PyDict_Check(cd0) ? PyDict_Copy(cd0) : PyDict_New();
            if (!cd) { Py_DECREF(old); Py_DECREF(c); Py_DECREF(hand); return -1; }
            int r1 = PyObject_SetAttr(c, k_basic_used, bu);
            int r2 = r1 < 0 ? -1 : PyObject_SetAttr(c, k_skill_used, su);
            int r3 = r2 < 0 ? -1 : PyObject_SetAttr(c, k_action_count, ac);
            int r4 = r3 < 0 ? -1 : PyObject_SetAttr(c, k_cooldowns, cd);
            Py_DECREF(cd); Py_DECREF(old);
            if (r4 < 0) { Py_DECREF(c); Py_DECREF(hand); return -1; }
        } else {
            if (PyObject_SetAttr(c, k_basic_used, m_zero) < 0 ||
                PyObject_SetAttr(c, k_skill_used, m_zero) < 0 ||
                PyObject_SetAttr(c, k_action_count, m_zero) < 0) { Py_DECREF(c); Py_DECREF(hand); return -1; }
        }
        Py_DECREF(c);
    }
    Py_DECREF(hand);
    return 0;
}

static int
p11_trigger_passives_full(PyObject *game, PyObject *team, PyObject *trigger,
                          PyObject *targs, PyObject *inputs_extra)
{
    PyObject *av[4] = {team, trigger, targs, inputs_extra};
    PyObject *meth = PyObject_GetAttrString(game, "trigger_passives");
    if (!meth) return -1;
    PyObject *r = PyObject_CallFunctionObjArgs(meth, team, trigger, targs, inputs_extra, NULL);
    Py_DECREF(meth);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

static int
p11_get_bool_attr(PyObject *o, PyObject *k, int *out)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    int b = PyObject_IsTrue(v);
    Py_DECREF(v);
    if (b < 0) return -1;
    *out = b;
    return 0;
}

/* _end_nested_extra_turn(self, team) */
static int
p11_nested_end(PyObject *game, PyObject *team)
{
    if (p11_team_clear_effects(team, "EXTRA_TURN_UP") < 0) return -1;
    PyObject *lr = g(team, k_limbo_return);
    if (!lr) return -1;
    int lrt = PyObject_IsTrue(lr);
    if (lrt < 0) { Py_DECREF(lr); return -1; }
    if (lrt) {
        PyObject *hand = g(team, k_hand);
        if (!hand) { Py_DECREF(lr); return -1; }
        int rc1 = list_extend_fast(hand, lr);
        Py_DECREF(hand);
        int rc2 = rc1 < 0 ? -1 : p11_list_clear(lr);
        Py_DECREF(lr);
        if (rc2 < 0) return -1;
    } else Py_DECREF(lr);
    PyObject *stack = PyObject_GetAttrString(game, "_nested_stack");
    if (!stack) return -1;
    Py_ssize_t sn = PyObject_Length(stack);
    if (sn < 0) { Py_DECREF(stack); return -1; }
    if (sn > 0) {
        PyObject *st = PySequence_GetItem(stack, sn - 1);
        if (!st) { Py_DECREF(stack); return -1; }
        if (PySequence_DelItem(stack, sn - 1) < 0) { Py_DECREF(st); Py_DECREF(stack); return -1; }
        int alive = 0;
        if (p11_get_bool_attr(team, k_alive, &alive) < 0) { Py_DECREF(st); Py_DECREF(stack); return -1; }
        if (alive) {
            if (p11_restore_turn_state(team, st) < 0) { Py_DECREF(st); Py_DECREF(stack); return -1; }
        }
        Py_DECREF(st);
    }
    Py_DECREF(stack);
    if (PyObject_SetAttrString(game, "_nested_depth", m_zero) < 0) return -1;
    PyObject *tn = g(team, k_name);
    if (!tn) return -1;
    PyObject *msg = NULL;
    if (acc_cstr(&msg, "  \xE2\x86\xA9 ") < 0 || p11_add(&msg, tn) < 0 ||
        acc_cstr(&msg, " 的额外回合结束，回到原回合") < 0) {
        Py_XDECREF(msg); Py_DECREF(tn); return -1;
    }
    Py_DECREF(tn);
    if (say_and_free(game, msg) < 0) return -1;
    int alive = 0;
    if (p11_get_bool_attr(team, k_alive, &alive) < 0) return -1;
    if (alive) {
        PyObject *hand = g(team, k_hand);
        if (!hand) return -1;
        int htr = PyObject_IsTrue(hand);
        Py_DECREF(hand);
        if (htr < 0) return -1;
        if (!htr) {
            if (p11_handle_death(game, team, Py_None, Py_None, Py_None) < 0) return -1;
        }
    }
    return 0;
}

/* _begin_nested_extra_turn(self, team) */
static int
p11_nested_begin(PyObject *game, PyObject *team)
{
    PyObject *st = p11_save_turn_state(team);
    if (!st) return -1;
    PyObject *stack = PyObject_GetAttrString(game, "_nested_stack");
    if (!stack) { Py_DECREF(st); return -1; }
    int rc = PyList_Append(stack, st);
    Py_DECREF(stack); Py_DECREF(st);
    if (rc < 0) return -1;
    if (PyObject_SetAttrString(team, "turn_skills", m_zero) < 0 ||
        PyObject_SetAttrString(team, "turn_basics", m_zero) < 0) return -1;
    PyObject *nl = PyList_New(0);
    if (!nl) return -1;
    rc = PyObject_SetAttrString(team, "stolen_this_turn", nl);
    Py_DECREF(nl);
    if (rc < 0) return -1;
    {
        PyObject *hand = g(team, k_hand);
        if (!hand) return -1;
        PyObject *snap = PySequence_List(hand);
        Py_DECREF(hand);
        if (!snap) return -1;
        Py_ssize_t hn = PyList_GET_SIZE(snap);
        for (Py_ssize_t i = 0; i < hn; i++) {
            PyObject *c = PyList_GET_ITEM(snap, i);
            if (PyObject_SetAttr(c, k_basic_used, m_zero) < 0 ||
                PyObject_SetAttr(c, k_skill_used, m_zero) < 0 ||
                PyObject_SetAttr(c, k_action_count, m_zero) < 0) { Py_DECREF(snap); return -1; }
        }
        Py_DECREF(snap);
    }
    PyObject *tn = g(team, k_name);
    if (!tn) return -1;
    PyObject *msg = NULL;
    if (acc_cstr(&msg, "\n───── ") < 0 || p11_add(&msg, tn) < 0 ||
        acc_cstr(&msg, " 的额外回合（嵌入当前回合，增伤 +100%）─────") < 0) {
        Py_XDECREF(msg); Py_DECREF(tn); return -1;
    }
    Py_DECREF(tn);
    if (say_and_free(game, msg) < 0) return -1;
    PyObject *r = PyObject_CallMethod(game, "_trigger_other_turn_start", "O", team);
    if (!r) return -1;
    Py_DECREF(r);
    r = PyObject_CallMethod(game, "_tick_turn_start_effects", "O", team);
    if (!r) return -1;
    Py_DECREF(r);
    int alive = 0, go = 0;
    if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) return -1;
    if (alive && !go) {
        PyObject *td = g(team, k_turn_damage);
        if (!td) return -1;
        PyObject *ie = PyDict_New();
        if (!ie) { Py_DECREF(td); return -1; }
        PyObject *kstr = p11_str("TURN_DAMAGE");
        if (kstr) { PyDict_SetItem(ie, kstr, td); Py_DECREF(kstr); }
        Py_DECREF(td);
        if (!kstr) { Py_DECREF(ie); return -1; }
        PyObject *trig = p11_str("turn_start");
        if (!trig) { Py_DECREF(ie); return -1; }
        int tp = p11_trigger_passives_full(game, team, trig, Py_None, ie);
        Py_DECREF(trig); Py_DECREF(ie);
        if (tp < 0) return -1;
    }
    if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) return -1;
    if (alive && !go) {
        r = PyObject_CallMethod(game, "_auto_skills", "O", team);
        if (!r) return -1;
        Py_DECREF(r);
    }
    return 0;
}

/* _run_nested_extra_turn(self, team) */
static int
p11_nested_run(PyObject *game, PyObject *team)
{
    PyObject *dep = PyObject_GetAttrString(game, "_nested_depth");
    PyObject *stack = PyObject_GetAttrString(game, "_nested_stack");
    if (!dep || !stack) { Py_XDECREF(dep); Py_XDECREF(stack); return -1; }
    int nest = 0;
    int g1 = PyObject_RichCompareBool(dep, m_one, Py_GE);
    Py_DECREF(dep);
    if (g1 < 0) { Py_DECREF(stack); return -1; }
    Py_ssize_t sn = PyObject_Length(stack);
    Py_DECREF(stack);
    if (sn < 0) return -1;
    if (g1 || sn >= 1) return p11_grant_extra_turn(game, team);
    if (PyObject_SetAttrString(game, "_nested_depth", m_one) < 0) return -1;
    if (p11_nested_begin(game, team) < 0) return -1;
    int alive = 0, go = 0;
    if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) return -1;
    if (!alive || go) return p11_nested_end(game, team);
    PyObject *tid = g(team, k_tid);
    PyObject *hooks = g(game, k_turn_hooks);
    if (!tid || !hooks) { Py_XDECREF(tid); Py_XDECREF(hooks); return -1; }
    int in_hooks = (PyDict_Check(hooks) && PyDict_Contains(hooks, tid) == 1);
    if (PyDict_Check(hooks) && in_hooks < 0) { Py_DECREF(tid); Py_DECREF(hooks); return -1; }
    if (in_hooks) {
        PyObject *fn = PyObject_GetItem(hooks, tid);
        Py_DECREF(tid); Py_DECREF(hooks);
        if (!fn) return -1;
        PyObject *r = PyObject_CallFunctionObjArgs(fn, game, team, NULL);
        Py_DECREF(fn);
        if (!r) return -1;
        Py_DECREF(r);
        return 0;
    }
    Py_DECREF(hooks);
    PyObject *ht = g(game, k_human_tids);
    PyObject *ctrls = g(game, k_controllers);
    if (!ht || !ctrls) { Py_XDECREF(ht); Py_XDECREF(ctrls); Py_DECREF(tid); return -1; }
    int is_human = PySequence_Contains(ht, tid);
    if (is_human < 0) { Py_DECREF(ht); Py_DECREF(ctrls); Py_DECREF(tid); return -1; }
    int rc = 0;
    if (is_human) {
        PyObject *mod = PyObject_GetAttrString((PyObject *)Py_TYPE(game), "__module__");
        PyObject *mname = NULL;
        if (mod && PyUnicode_Check(mod)) {
            const char *mu = PyUnicode_AsUTF8(mod);
            const char *dot = mu ? strrchr(mu, '.') : NULL;
            char buf[256];
            if (dot) {
                size_t plen = (size_t)(dot - mu);
                if (plen > 230) plen = 230;
                memcpy(buf, mu, plen);
                buf[plen] = 0;
                strcat(buf, ".cli");
            } else strcpy(buf, "engine.cli");
            mname = p11_str(buf);
        }
        Py_XDECREF(mod);
        if (!mname) { Py_DECREF(ht); Py_DECREF(ctrls); Py_DECREF(tid); return -1; }
        PyObject *cli = PyImport_ImportModule(PyUnicode_AsUTF8(mname));
        Py_DECREF(mname);
        if (!cli) { Py_DECREF(ht); Py_DECREF(ctrls); Py_DECREF(tid); return -1; }
        PyObject *pt = PyObject_GetAttrString(cli, "player_turn");
        Py_DECREF(cli);
        if (!pt) { Py_DECREF(ht); Py_DECREF(ctrls); Py_DECREF(tid); return -1; }
        PyObject *r = PyObject_CallFunctionObjArgs(pt, game, team, NULL);
        Py_DECREF(pt);
        if (!r) { rc = -1; } else Py_DECREF(r);
    } else {
        int in_c = (PyDict_Check(ctrls) && PyDict_Contains(ctrls, tid) == 1);
        if (PyDict_Check(ctrls) && in_c < 0) { Py_DECREF(ht); Py_DECREF(ctrls); Py_DECREF(tid); return -1; }
        if (in_c) {
            PyObject *fn = PyObject_GetItem(ctrls, tid);
            if (!fn) { Py_DECREF(ht); Py_DECREF(ctrls); Py_DECREF(tid); return -1; }
            PyObject *r = PyObject_CallFunctionObjArgs(fn, game, team, NULL);
            Py_DECREF(fn);
            if (!r) rc = -1; else Py_DECREF(r);
        }
    }
    Py_DECREF(ht); Py_DECREF(ctrls); Py_DECREF(tid);
    /* finally */
    PyObject *dep2 = PyObject_GetAttrString(game, "_nested_depth");
    if (!dep2) return -1;
    int dtr = PyObject_IsTrue(dep2);
    Py_DECREF(dep2);
    if (dtr < 0) return -1;
    if (dtr) {
        int er = p11_nested_end(game, team);
        if (rc == 0) rc = er;
    }
    return rc;
}

/* finish_nested_extra_turn(self, team) */
static int
p11_finish_nested(PyObject *game, PyObject *team)
{
    PyObject *stack = PyObject_GetAttrString(game, "_nested_stack");
    if (!stack) return -1;
    int tr = PyObject_IsTrue(stack);
    Py_DECREF(stack);
    if (tr < 0) return -1;
    if (!tr) return 0;
    if (p11_nested_end(game, team) < 0) return -1;
    int alive = 0, go = 0;
    if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) return -1;
    if (alive && !go) {
        PyObject *tid = g(team, k_tid);
        PyObject *hooks = g(game, k_turn_hooks);
        if (!tid || !hooks) { Py_XDECREF(tid); Py_XDECREF(hooks); return -1; }
        int in_hooks = 0;
        if (PyDict_Check(hooks)) {
            in_hooks = PyDict_Contains(hooks, tid);
            if (in_hooks < 0) { Py_DECREF(tid); Py_DECREF(hooks); return -1; }
        }
        if (in_hooks) {
            PyObject *fn = PyObject_GetItem(hooks, tid);
            Py_DECREF(tid); Py_DECREF(hooks);
            if (!fn) return -1;
            PyObject *r = PyObject_CallFunctionObjArgs(fn, game, team, NULL);
            Py_DECREF(fn);
            if (!r) return -1;
            Py_DECREF(r);
            return 0;
        }
        Py_DECREF(tid); Py_DECREF(hooks);
    }
    return 0;
}

/* =====================================================================
 * 第十一部分（续）：_auto_skills / _tick_turn_start_effects / clear_effects_on /
 * do_basic / do_skill / do_ult / 行动条与主循环
 * ===================================================================== */

static int
p11_inc_attr(PyObject *o, PyObject *k)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    PyObject *nv = PyNumber_Add(v, m_one);
    Py_DECREF(v);
    if (!nv) return -1;
    int rc = PyObject_SetAttr(o, k, nv);
    Py_DECREF(nv);
    return rc;
}

static PyObject *
p11_new_int(long long v)
{
    return PyLong_FromLongLong(v);
}

static PyObject *
p11_new_str(const char *s)
{
    return PyUnicode_FromString(s);
}

static int
p11_is_heir(PyObject *card)
{
    static const char *names[] = {"aglaea", "tribbie", "mydei", "castorice", "anaxa", "hyacine",
        "cipher", "phainon", "cerydra", "hysilens", "evernight", "dan_heng_ter", "cyrene", "trail_mem"};
    PyObject *ck = g(card, k_key);
    if (!ck) return -1;
    int hit = 0;
    if (PyUnicode_Check(ck)) {
        const char *u = PyUnicode_AsUTF8(ck);
        if (u) {
            for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); i++) {
                if (strcmp(u, names[i]) == 0) { hit = 1; break; }
            }
        }
    }
    Py_DECREF(ck);
    return hit;
}

/* _form_tier(self, team) -> int */
static PyObject *
p11_form_tier(PyObject *team)
{
    PyObject *effects = g(team, k_effects);
    if (!effects) return NULL;
    PyObject *seq = PySequence_Fast(effects, "effects");
    Py_DECREF(effects);
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PySequence_Fast_GET_ITEM(seq, i);
        int isf = p11_attr_eq_cstr(e, k_key, "FORM");
        if (isf < 0) { Py_DECREF(seq); return NULL; }
        if (isf) {
            PyObject *d = g(e, k_data);
            Py_DECREF(seq);
            if (!d) return NULL;
            PyObject *r = p11_int_obj(d);
            Py_DECREF(d);
            return r;
        }
    }
    Py_DECREF(seq);
    return PyLong_FromLong(0);
}

/* _tick_turn_start_effects(self, team) */
static int
p11_tick_turn_start_effects(PyObject *game, PyObject *team)
{
    PyObject *effects = g(team, k_effects);
    if (!effects) return -1;
    PyObject *snap = PySequence_List(effects);
    Py_DECREF(effects);
    if (!snap) return -1;
    Py_ssize_t en = PyList_GET_SIZE(snap);
    for (Py_ssize_t i = 0; i < en; i++) {
        PyObject *e = PyList_GET_ITEM(snap, i);
        int isk = p11_attr_eq_cstr(e, k_key, "KAFKA_DOT");
        if (isk < 0) { Py_DECREF(snap); return -1; }
        if (!isk) continue;
        PyObject *stid = g(e, k_source_team);
        if (!stid) { Py_DECREF(snap); return -1; }
        PyObject *src_team = team_by_tid_impl(game, stid);
        Py_DECREF(stid);
        if (!src_team) { Py_DECREF(snap); return -1; }
        int alive = 0;
        if (src_team != Py_None && p11_get_bool_attr(src_team, k_alive, &alive) < 0) { Py_DECREF(src_team); Py_DECREF(snap); return -1; }
        if (src_team == Py_None || !alive) { Py_DECREF(src_team); continue; }
        PyObject *suid = g(e, k_source_uid);
        if (!suid) { Py_DECREF(src_team); Py_DECREF(snap); return -1; }
        PyObject *caster = p11_card_by_uid(src_team, suid);
        Py_DECREF(suid);
        if (!caster) { Py_DECREF(src_team); Py_DECREF(snap); return -1; }
        if (caster == Py_None) {
            Py_DECREF(caster);
            PyObject *sh = g(src_team, k_hand);
            if (!sh) { Py_DECREF(src_team); Py_DECREF(snap); return -1; }
            caster = PySequence_GetItem(sh, 0);
            Py_DECREF(sh);
            if (!caster) { Py_DECREF(src_team); Py_DECREF(snap); return -1; }
        }
        PyObject *tlist = PyList_New(1);
        if (!tlist) { Py_DECREF(caster); Py_DECREF(src_team); Py_DECREF(snap); return -1; }
        PyList_SET_ITEM(tlist, 0, Py_NewRef(team));
        PyObject *kind = p11_new_str("dot");
        if (!kind) { Py_DECREF(tlist); Py_DECREF(caster); Py_DECREF(src_team); Py_DECREF(snap); return -1; }
        PyObject *ctx = PyObject_CallFunctionObjArgs(g_ctx_type, game, src_team, caster, kind, Py_None, tlist, NULL);
        Py_DECREF(kind); Py_DECREF(tlist); Py_DECREF(caster); Py_DECREF(src_team);
        if (!ctx) { Py_DECREF(snap); return -1; }
        PyObject *msg = NULL;
        if (acc_cstr(&msg, "  \xE2\x9A\xA1 雷持续伤害触发") < 0) { Py_XDECREF(msg); Py_DECREF(ctx); Py_DECREF(snap); return -1; }
        if (say_and_free(game, msg) < 0) { Py_DECREF(ctx); Py_DECREF(snap); return -1; }
        PyObject *r = apply_packet_impl(game, ctx, team, m_one, m_zero, m_zero, 1);
        Py_DECREF(ctx);
        if (!r) { Py_DECREF(snap); return -1; }
        Py_DECREF(r);
        int alive2 = 0;
        if (p11_get_bool_attr(team, k_alive, &alive2) < 0) { Py_DECREF(snap); return -1; }
        if (!alive2) { Py_DECREF(snap); return 0; }
    }
    Py_DECREF(snap);
    /* 黑天鹅 奥迹 */
    PyObject *stacks = p11_team_effect_sum(team, "OMEN");
    if (!stacks) return -1;
    int pos = PyObject_RichCompareBool(stacks, m_zero, Py_GT);
    if (pos < 0) { Py_DECREF(stacks); return -1; }
    int alive = 0;
    if (p11_get_bool_attr(team, k_alive, &alive) < 0) { Py_DECREF(stacks); return -1; }
    if (pos && alive) {
        PyObject *hand = g(team, k_hand);
        if (!hand) { Py_DECREF(stacks); return -1; }
        Py_ssize_t hn = PyObject_Length(hand);
        Py_DECREF(hand);
        if (hn < 0) { Py_DECREF(stacks); return -1; }
        long long sv = 0;
        PyObject *si = p11_int_obj(stacks);
        if (!si) { Py_DECREF(stacks); return -1; }
        sv = PyLong_AsLongLong(si);
        Py_DECREF(si);
        if (sv == -1 && PyErr_Occurred()) { Py_DECREF(stacks); return -1; }
        long long n = sv < (long long)hn ? sv : (long long)hn;
        if (n > 0) {
            PyObject *nobj = p11_new_int(n);
            PyObject *is_player = g(team, k_is_player);
            if (!nobj || !is_player) { Py_XDECREF(nobj); Py_XDECREF(is_player); Py_DECREF(stacks); return -1; }
            int player = PyObject_IsTrue(is_player);
            Py_DECREF(is_player);
            if (player < 0) { Py_DECREF(nobj); Py_DECREF(stacks); return -1; }
            PyObject *prompt;
            if (player) {
                prompt = NULL;
                if (acc_cstr(&prompt, "奥迹：自选 ") < 0 || acc_ll(&prompt, n) < 0 || acc_cstr(&prompt, " 张弃掉") < 0) {
                    Py_XDECREF(prompt); Py_DECREF(nobj); Py_DECREF(stacks); return -1;
                }
            } else {
                prompt = p11_new_str("");
                if (!prompt) { Py_DECREF(nobj); Py_DECREF(stacks); return -1; }
            }
            PyObject *cards = p11_choose_from_hand(game, team, nobj, 1, prompt);
            Py_DECREF(prompt); Py_DECREF(nobj);
            if (!cards) { Py_DECREF(stacks); return -1; }
            PyObject *discard_to = p11_new_str("discard");
            if (!discard_to) { Py_DECREF(cards); Py_DECREF(stacks); return -1; }
            int rc = discard_cards_impl(game, team, cards, discard_to);
            Py_DECREF(discard_to);
            if (rc < 0) { Py_DECREF(cards); Py_DECREF(stacks); return -1; }
            PyObject *tn = g(team, k_name);
            if (!tn) { Py_DECREF(cards); Py_DECREF(stacks); return -1; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xF0\x9F\xA6\xA2 奥迹发作：") < 0 || p11_add(&msg, tn) < 0 ||
                acc_cstr(&msg, " 自弃 ") < 0 || acc_ll(&msg, (long long)PyList_GET_SIZE(cards)) < 0 ||
                acc_cstr(&msg, " 张") < 0) {
                Py_XDECREF(msg); Py_DECREF(tn); Py_DECREF(cards); Py_DECREF(stacks); return -1;
            }
            Py_DECREF(tn);
            if (say_and_free(game, msg) < 0) { Py_DECREF(cards); Py_DECREF(stacks); return -1; }
            PyObject *hand2 = g(team, k_hand);
            if (!hand2) { Py_DECREF(cards); Py_DECREF(stacks); return -1; }
            int htr = PyObject_IsTrue(hand2);
            Py_DECREF(hand2);
            if (htr < 0) { Py_DECREF(cards); Py_DECREF(stacks); return -1; }
            if (!htr) {
                int dr = p11_handle_death(game, team, Py_None, Py_None, cards);
                Py_DECREF(cards); Py_DECREF(stacks);
                return dr;
            }
            Py_DECREF(cards);
        }
    }
    Py_DECREF(stacks);
    return 0;
}

/* _auto_skills(self, team) */
static int
p11_auto_skills(PyObject *game, PyObject *team)
{
    PyObject *hand = g(team, k_hand);
    if (!hand) return -1;
    PyObject *snap = PySequence_List(hand);
    Py_DECREF(hand);
    if (!snap) return -1;
    Py_ssize_t hn = PyList_GET_SIZE(snap);
    int rc = 0;
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PyList_GET_ITEM(snap, i);
        PyObject *kit = kit_of(game, c);
        if (!kit) { rc = -1; break; }
        PyObject *auto_sd = (kit != Py_None && PyDict_Check(kit)) ? PyDict_GetItemString(kit, "auto_skill") : NULL;
        if (auto_sd) Py_INCREF(auto_sd);
        Py_DECREF(kit);
        int atr = auto_sd ? PyObject_IsTrue(auto_sd) : 0;
        if (atr < 0) { Py_XDECREF(auto_sd); rc = -1; break; }
        if (!atr) { Py_XDECREF(auto_sd); continue; }
        PyObject *uid = g(c, k_uid);
        PyObject *used = g(team, k_used_auto_skill);
        if (!uid || !used) { Py_XDECREF(uid); Py_XDECREF(used); Py_XDECREF(auto_sd); rc = -1; break; }
        int hasu = (PySet_Check(used) ? PySet_Contains(used, uid) : PySequence_Contains(used, uid));
        if (hasu < 0) { Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); rc = -1; break; }
        if (hasu) { Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); continue; }
        int l5 = p11_team_has_effect(team, "LOCK5");
        if (l5 < 0) { Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); rc = -1; break; }
        if (l5) {
            PyObject *stars = g(c, k_stars);
            if (!stars) { Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); rc = -1; break; }
            int ge5 = PyObject_RichCompareBool(stars, m_five, Py_GE);
            Py_DECREF(stars);
            if (ge5 < 0) { Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); rc = -1; break; }
            if (ge5) { Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); continue; }
        }
        PyObject *thr_o = PyDict_GetItemString(auto_sd, "threshold");
        PyObject *thr;
        if (thr_o) thr = Py_NewRef(thr_o);
        else { thr = PyLong_FromLong(3); }
        if (!thr) { Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); rc = -1; break; }
        PyObject *enemies = alive_enemies_impl(game, team);
        if (!enemies) { Py_DECREF(thr); Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); rc = -1; break; }
        PyObject *low = PyList_New(0);
        if (!low) { Py_DECREF(enemies); Py_DECREF(thr); Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); rc = -1; break; }
        Py_ssize_t en = PyObject_Length(enemies);
        for (Py_ssize_t ei = 0; ei < en; ei++) {
            PyObject *t = PySequence_GetItem(enemies, ei);
            if (!t) { rc = -1; break; }
            PyObject *th = g(t, k_hand);
            if (!th) { Py_DECREF(t); rc = -1; break; }
            Py_ssize_t thn = PyObject_Length(th);
            Py_DECREF(th);
            if (thn < 0) { Py_DECREF(t); rc = -1; break; }
            PyObject *thn_o = PyLong_FromSsize_t(thn);
            int le = thn_o ? PyObject_RichCompareBool(thn_o, thr, Py_LE) : -1;
            Py_XDECREF(thn_o);
            if (le < 0) { Py_DECREF(t); rc = -1; break; }
            if (le) { if (PyList_Append(low, t) < 0) { Py_DECREF(t); rc = -1; break; } }
            Py_DECREF(t);
        }
        Py_DECREF(enemies); Py_DECREF(thr);
        if (rc < 0) { Py_DECREF(low); Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); break; }
        if (PyList_GET_SIZE(low) == 0) { Py_DECREF(low); Py_DECREF(uid); Py_DECREF(used); Py_DECREF(auto_sd); continue; }
        PyObject *addrc = PyObject_CallMethod(used, "add", "O", uid);
        Py_DECREF(used); Py_DECREF(uid);
        if (!addrc) { Py_DECREF(low); Py_DECREF(auto_sd); rc = -1; break; }
        Py_DECREF(addrc);
        PyObject *tgt = Py_NewRef(PyList_GET_ITEM(low, 0));
        Py_DECREF(low);
        PyObject *cn = g(c, k_name), *tn = g(tgt, k_name);
        if (!cn || !tn) { Py_XDECREF(cn); Py_XDECREF(tn); Py_DECREF(tgt); Py_DECREF(auto_sd); rc = -1; break; }
        PyObject *msg = NULL;
        if (acc_cstr(&msg, "  \xE2\x9A\x99 ") < 0 || p11_add(&msg, cn) < 0 ||
            acc_cstr(&msg, " 触发自动战技 → ") < 0 || p11_add(&msg, tn) < 0) {
            Py_XDECREF(msg); Py_DECREF(cn); Py_DECREF(tn); Py_DECREF(tgt); Py_DECREF(auto_sd); rc = -1; break;
        }
        Py_DECREF(cn); Py_DECREF(tn);
        if (say_and_free(game, msg) < 0) { Py_DECREF(tgt); Py_DECREF(auto_sd); rc = -1; break; }
        if (p11_gain_strange_energy(team) < 0) { Py_DECREF(tgt); Py_DECREF(auto_sd); rc = -1; break; }
        PyObject *impl = PyDict_GetItemString(auto_sd, "impl");
        if (!impl) { Py_DECREF(tgt); Py_DECREF(auto_sd); PyErr_SetString(PyExc_KeyError, "impl"); rc = -1; break; }
        Py_INCREF(impl);
        PyObject *tlist = PyList_New(1);
        PyObject *alist = PyList_New(0);
        PyObject *kind = p11_new_str("auto");
        if (!tlist || !alist || !kind) {
            Py_XDECREF(tlist); Py_XDECREF(alist); Py_XDECREF(kind); Py_DECREF(impl); Py_DECREF(tgt); Py_DECREF(auto_sd);
            rc = -1; break;
        }
        PyList_SET_ITEM(tlist, 0, tgt); /* 转移引用 */
        PyObject *res = p11_run_impl(game, team, c, impl, tlist, alist, kind, Py_None, m_zero, Py_None, m_zero);
        Py_DECREF(impl); Py_DECREF(tlist); Py_DECREF(alist); Py_DECREF(kind); Py_DECREF(auto_sd);
        if (!res) { rc = -1; break; }
        Py_DECREF(res);
    }
    Py_DECREF(snap);
    return rc;
}

/* clear_effects_on(self, team, mode, eid, ctx=None) -> list[Effect] */
static PyObject *
p11_clear_effects_on(PyObject *game, PyObject *team, PyObject *mode_o, PyObject *eid_o, PyObject *ctx)
{
    PyObject *removed = PyList_New(0);
    if (!removed) return NULL;
    int eid_truth = PyObject_IsTrue(eid_o);
    if (eid_truth < 0) { Py_DECREF(removed); return NULL; }
    if (eid_truth) {
        PyObject *effects = g(team, k_effects);
        if (!effects) { Py_DECREF(removed); return NULL; }
        PyObject *snap = PySequence_List(effects);
        Py_DECREF(effects);
        if (!snap) { Py_DECREF(removed); return NULL; }
        Py_ssize_t en = PyList_GET_SIZE(snap);
        for (Py_ssize_t i = 0; i < en; i++) {
            PyObject *e = PyList_GET_ITEM(snap, i);
            PyObject *ee = g(e, k_eid);
            if (!ee) { Py_DECREF(snap); Py_DECREF(removed); return NULL; }
            int eq = PyObject_RichCompareBool(ee, eid_o, Py_EQ);
            Py_DECREF(ee);
            if (eq < 0) { Py_DECREF(snap); Py_DECREF(removed); return NULL; }
            if (eq) {
                PyObject *effects2 = g(team, k_effects);
                if (!effects2) { Py_DECREF(snap); Py_DECREF(removed); return NULL; }
                int rr = py_list_remove(effects2, e);
                Py_DECREF(effects2);
                if (rr < 0) { Py_DECREF(snap); Py_DECREF(removed); return NULL; }
                if (PyList_Append(removed, e) < 0) { Py_DECREF(snap); Py_DECREF(removed); return NULL; }
            }
        }
        Py_DECREF(snap);
        return removed;
    }
    long long mode = 0;
    if (obj_to_ll(mode_o, &mode) < 0) { Py_DECREF(removed); return NULL; }
    if (!(mode >= 0 && mode <= 3)) {
        PyErr_SetString(PyExc_KeyError, "mode");
        Py_DECREF(removed);
        return NULL;
    }
    PyObject *assets = g(game, s_assets_k);
    if (!assets) { Py_DECREF(removed); return NULL; }
    PyObject *eby = PyObject_GetAttrString(assets, "effect_by_key");
    Py_DECREF(assets);
    if (!eby) { Py_DECREF(removed); return NULL; }
    PyObject *effects = g(team, k_effects);
    if (!effects) { Py_DECREF(eby); Py_DECREF(removed); return NULL; }
    PyObject *cands = PyList_New(0);
    if (!cands) { Py_DECREF(effects); Py_DECREF(eby); Py_DECREF(removed); return NULL; }
    Py_ssize_t en = PyObject_Length(effects);
    if (en < 0) { Py_DECREF(cands); Py_DECREF(effects); Py_DECREF(eby); Py_DECREF(removed); return NULL; }
    for (Py_ssize_t i = 0; i < en; i++) {
        PyObject *e = PySequence_GetItem(effects, i);
        if (!e) { Py_DECREF(cands); Py_DECREF(effects); Py_DECREF(eby); Py_DECREF(removed); return NULL; }
        PyObject *ek = g(e, k_key);
        if (!ek) { Py_DECREF(e); Py_DECREF(cands); Py_DECREF(effects); Py_DECREF(eby); Py_DECREF(removed); return NULL; }
        PyObject *meta = PyDict_Check(eby) ? PyDict_GetItem(eby, ek) : NULL;
        if (!meta) PyErr_SetString(PyExc_KeyError, "effect_by_key");
        PyObject *kind = (meta && PyDict_Check(meta)) ? PyDict_GetItemString(meta, "kind") : NULL;
        int match = 0;
        if (meta) {
            if (mode == 0) match = kind ? p11_obj_eq_cstr(kind, "buff") : 0;
            else if (mode == 1 || mode == 3) match = kind ? p11_obj_eq_cstr(kind, "debuff") : 0;
            else if (mode == 2) match = kind ? (p11_obj_eq_cstr(kind, "buff") || p11_obj_eq_cstr(kind, "debuff") || p11_obj_eq_cstr(kind, "special")) : 0;
        }
        Py_DECREF(ek);
        if (!meta) { Py_DECREF(e); Py_DECREF(cands); Py_DECREF(effects); Py_DECREF(eby); Py_DECREF(removed); return NULL; }
        if (match) { if (PyList_Append(cands, e) < 0) { Py_DECREF(e); Py_DECREF(cands); Py_DECREF(effects); Py_DECREF(eby); Py_DECREF(removed); return NULL; } }
        Py_DECREF(e);
    }
    Py_DECREF(effects);
    Py_DECREF(eby);
    if (PyList_GET_SIZE(cands) == 0) { Py_DECREF(cands); return removed; }
    if (mode == 3) {
        PyObject *pick = NULL;
        PyObject *is_player = g(team, k_is_player);
        if (!is_player) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
        int player = PyObject_IsTrue(is_player);
        Py_DECREF(is_player);
        if (player < 0) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
        int ctx_player = 0;
        if (player && ctx && ctx != Py_None) {
            PyObject *cteam = PyObject_GetAttrString(ctx, "team");
            if (!cteam) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
            PyObject *cpl = g(cteam, k_is_player);
            Py_DECREF(cteam);
            if (!cpl) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
            ctx_player = PyObject_IsTrue(cpl);
            Py_DECREF(cpl);
            if (ctx_player < 0) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
        }
        if (player && ctx && ctx != Py_None && ctx_player) {
            PyObject *assets = g(game, s_assets_k);
            if (!assets) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
            PyObject *eby = PyObject_GetAttrString(assets, "effect_by_key");
            Py_DECREF(assets);
            if (!eby) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
            PyObject *opts = PyList_New(0);
            Py_ssize_t cn = PyList_GET_SIZE(cands);
            for (Py_ssize_t i = 0; i < cn && opts; i++) {
                PyObject *e = PyList_GET_ITEM(cands, i);
                PyObject *ek = g(e, k_key);
                PyObject *dat = g(e, k_data);
                PyObject *meta = (ek && PyDict_Check(eby)) ? PyDict_GetItem(eby, ek) : NULL;
                PyObject *nm = (meta && PyDict_Check(meta)) ? PyDict_GetItemString(meta, "name") : NULL;
                PyObject *msg = NULL;
                if (!ek || !dat || !nm ||
                    p11_add(&msg, nm) < 0 || acc_cstr(&msg, "(data=") < 0 || acc_obj(&msg, dat) < 0 || acc_cstr(&msg, ")") < 0) {
                    Py_XDECREF(msg); Py_XDECREF(ek); Py_XDECREF(dat); Py_DECREF(opts); Py_DECREF(eby); Py_DECREF(cands); Py_DECREF(removed); return NULL;
                }
                Py_DECREF(ek); Py_DECREF(dat);
                if (PyList_Append(opts, msg) < 0) { Py_DECREF(msg); Py_DECREF(opts); Py_DECREF(eby); Py_DECREF(cands); Py_DECREF(removed); return NULL; }
                Py_DECREF(msg);
            }
            Py_DECREF(eby);
            if (!opts) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
            PyObject *pr = p11_new_str("选择要清除的负面效果");
            if (!pr) { Py_DECREF(opts); Py_DECREF(cands); Py_DECREF(removed); return NULL; }
            PyObject *idx = p11_ask1(game, opts, pr);
            Py_DECREF(pr);
            if (!idx) { Py_DECREF(opts); Py_DECREF(cands); Py_DECREF(removed); return NULL; }
            PyObject *sel = p11_pick_by_idx(cands, idx);
            Py_DECREF(idx); Py_DECREF(opts);
            if (!sel) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
            pick = sel;
        } else {
            pick = Py_NewRef(PyList_GET_ITEM(cands, 0));
        }
        PyObject *effects2 = g(team, k_effects);
        if (!effects2) { Py_DECREF(pick); Py_DECREF(cands); Py_DECREF(removed); return NULL; }
        int rr = py_list_remove(effects2, pick);
        Py_DECREF(effects2);
        if (rr < 0) { Py_DECREF(pick); Py_DECREF(cands); Py_DECREF(removed); return NULL; }
        if (PyList_Append(removed, pick) < 0) { Py_DECREF(pick); Py_DECREF(cands); Py_DECREF(removed); return NULL; }
        Py_DECREF(pick); Py_DECREF(cands);
        return removed;
    }
    Py_ssize_t cn = PyList_GET_SIZE(cands);
    for (Py_ssize_t i = 0; i < cn; i++) {
        PyObject *e = PyList_GET_ITEM(cands, i);
        PyObject *effects2 = g(team, k_effects);
        if (!effects2) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
        int rr = py_list_remove(effects2, e);
        Py_DECREF(effects2);
        if (rr < 0) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
        if (PyList_Append(removed, e) < 0) { Py_DECREF(cands); Py_DECREF(removed); return NULL; }
    }
    Py_DECREF(cands);
    return removed;
}

/* 通用：读取 sd["impl"] 新引用；缺失时抛 KeyError */
static PyObject *
p11_sd_impl(PyObject *sd)
{
    PyObject *v = PyDict_Check(sd) ? PyDict_GetItemString(sd, "impl") : NULL;
    if (!v) { PyErr_SetString(PyExc_KeyError, "impl"); return NULL; }
    return Py_NewRef(v);
}

/* 通用：from-target 列表为 None 时选择敌方目标 */
static PyObject *
p11_maybe_choose_enemy(PyObject *game, PyObject *team, PyObject *needs_o, PyObject *targets)
{
    if (targets && targets != Py_None) return Py_NewRef(targets);
    return p11_choose_targets(game, team, needs_o, 0);
}

/* do_basic(self, team, card, targets=None, use_energy=0) -> bool */
static PyObject *
p11_do_basic(PyObject *game, PyObject *team, PyObject *card, PyObject *targets_arg, PyObject *use_energy)
{
    PyObject *av[2] = {team, card};
    PyObject *sd = gm_basic_option(game, av, 2, NULL);
    if (!sd) return NULL;
    if (sd == Py_None) { Py_DECREF(sd); Py_RETURN_FALSE; }
    PyObject *kit = kit_of(game, card);
    if (!kit) { Py_DECREF(sd); return NULL; }
    PyObject *skills = NULL;
    if (kit != Py_None && PyDict_Check(kit)) {
        PyObject *sk = PyDict_GetItemString(kit, "skills");
        if (sk) skills = Py_NewRef(sk);
    }
    if (!skills) { skills = PyDict_New(); if (!skills) { Py_DECREF(kit); Py_DECREF(sd); return NULL; } }
    PyObject *kind = p11_new_str("basic");
    PyObject *eimpl = NULL, *impl = NULL, *targets = NULL, *empty_args = NULL, *emptylist = NULL;
    PyObject *res = NULL;
    long long extra_bonus = 0;
    long long needs = 1;
    int ok = 0;
    if (!kind) goto db_cleanup;
    /* 强化普攻判定 */
    {
        PyObject *eb = PyDict_GetItemString(skills, "enhanced_basic");
        int has_eb = (eb != NULL);
        if (has_eb) {
            int rq = p11_req_ok(team, eb);
            if (rq < 0) goto db_cleanup;
            if (rq) {
                PyObject *sget = PyDict_GetItemString(skills, "enhanced_basic");
                if (sget == sd) {
                    PyObject *nk = p11_new_str("enhanced_basic");
                    if (!nk) goto db_cleanup;
                    Py_DECREF(kind); kind = nk;
                }
            }
        }
    }
    impl = p11_sd_impl(sd);
    if (!impl) goto db_cleanup;
    {
        PyObject *ck = g(card, k_key);
        if (!ck) goto db_cleanup;
        int is_sparxie = p11_obj_eq_cstr(ck, "sparxie");
        Py_DECREF(ck);
        if (is_sparxie) {
            int carn = p11_team_has_effect(team, "CARNIVAL");
            if (carn < 0) goto db_cleanup;
            if (carn) {
                int cplus = p11_team_has_effect(team, "CARNIVAL_PLUS");
                if (cplus < 0) goto db_cleanup;
                PyObject *ni = p11_new_str(cplus ? "std:basic_carnival3" : "std:basic_carnival2");
                if (!ni) goto db_cleanup;
                Py_DECREF(impl); impl = ni;
            }
        }
    }
    {
        PyObject *xeb = g(card, k_extra_basic);
        PyObject *bu = g(card, k_basic_used);
        if (!xeb || !bu) { Py_XDECREF(xeb); Py_XDECREF(bu); goto db_cleanup; }
        int xpos = PyObject_RichCompareBool(xeb, m_zero, Py_GT);
        int buge = xpos < 0 ? -1 : PyObject_RichCompareBool(bu, m_one, Py_GE);
        if (xpos < 0 || buge < 0) { Py_DECREF(xeb); Py_DECREF(bu); goto db_cleanup; }
        if (xpos && buge) {
            PyObject *nx = PyNumber_Subtract(xeb, m_one);
            if (!nx) { Py_DECREF(xeb); Py_DECREF(bu); goto db_cleanup; }
            int s1 = PyObject_SetAttr(card, k_extra_basic, nx);
            Py_DECREF(nx);
            PyObject *bonus = g(card, k_extra_basic_bonus);
            if (s1 < 0 || !bonus) { Py_XDECREF(bonus); Py_DECREF(xeb); Py_DECREF(bu); goto db_cleanup; }
            long long bv = 0;
            if (obj_to_ll(bonus, &bv) < 0) { Py_DECREF(bonus); Py_DECREF(xeb); Py_DECREF(bu); goto db_cleanup; }
            extra_bonus = bv;
            Py_DECREF(bonus);
            if (PyObject_SetAttr(card, k_extra_basic_bonus, m_zero) < 0) { Py_DECREF(xeb); Py_DECREF(bu); goto db_cleanup; }
        }
        Py_DECREF(xeb); Py_DECREF(bu);
    }
    {
        PyObject *no = p11_dget(sd, "needs");
        if (no) {
            PyObject *ni = p11_int_obj(no);
            Py_DECREF(no);
            if (!ni) goto db_cleanup;
            needs = PyLong_AsLongLong(ni);
            Py_DECREF(ni);
            if (needs == -1 && PyErr_Occurred()) goto db_cleanup;
        } else needs = 1;
    }
    {
        PyObject *needs_o = p11_new_int(needs);
        if (!needs_o) goto db_cleanup;
        targets = p11_maybe_choose_enemy(game, team, needs_o, targets_arg);
        Py_DECREF(needs_o);
        if (!targets) goto db_cleanup;
    }
    {
        Py_ssize_t tn = PyObject_Length(targets);
        if (tn < 0) goto db_cleanup;
        int truth = PyObject_IsTrue(targets);
        if (truth < 0) goto db_cleanup;
        if (!truth && needs > 0) { Py_DECREF(sd); Py_DECREF(kit); Py_DECREF(skills); Py_DECREF(kind);
            Py_XDECREF(impl); Py_DECREF(targets); Py_RETURN_FALSE; }
    }
    if (p11_gain_strange_energy(team) < 0) goto db_cleanup;
    {
        PyObject *u = p11_use_strange_energy(game, team, use_energy);
        if (!u) goto db_cleanup;
        Py_DECREF(u);
    }
    {
        PyObject *consume = p11_dget(sd, "consume");
        if (consume) {
            int rc = p11_consume_effect(team, consume);
            Py_DECREF(consume);
            if (rc < 0) goto db_cleanup;
        }
    }
    PyObject *old_sp = g(team, k_sp);
    if (!old_sp) goto db_cleanup;
    {
        PyObject *sp_add = PyNumber_Add(old_sp, m_one);
        if (!sp_add) { Py_DECREF(old_sp); goto db_cleanup; }
        int lt = PyObject_RichCompareBool(sp_add, m_five, Py_LT);
        if (lt < 0) { Py_DECREF(sp_add); Py_DECREF(old_sp); goto db_cleanup; }
        PyObject *nsp = lt ? Py_NewRef(sp_add) : Py_NewRef(m_five);
        Py_DECREF(sp_add);
        int s = PyObject_SetAttr(team, k_sp, nsp);
        Py_DECREF(nsp);
        if (s < 0) { Py_DECREF(old_sp); goto db_cleanup; }
    }
    {
        PyObject *six = p11_new_int(6);
        int ge = six ? p11_gain_energy(game, team, card, six) : -1;
        Py_XDECREF(six);
        if (ge < 0) { Py_DECREF(old_sp); goto db_cleanup; }
    }
    PyObject *before = g(team, k_turn_damage);
    if (!before) { Py_DECREF(old_sp); goto db_cleanup; }
    long long digit_bonus = 0;
    {
        PyObject *ck = g(card, k_key);
        if (!ck) { Py_DECREF(before); Py_DECREF(old_sp); goto db_cleanup; }
        int is_sw = p11_obj_eq_cstr(ck, "silverwolf999");
        Py_DECREF(ck);
        if (is_sw) {
            int fm = p11_team_has_effect(team, "FORM");
            if (fm < 0) { Py_DECREF(before); Py_DECREF(old_sp); goto db_cleanup; }
            if (fm) digit_bonus = 2;
        }
    }
    empty_args = PyList_New(0);
    if (!empty_args) { Py_DECREF(before); Py_DECREF(old_sp); goto db_cleanup; }
    {
        PyObject *eb_o = p11_new_int(extra_bonus);
        PyObject *db_o = p11_new_int(digit_bonus);
        if (!eb_o || !db_o) { Py_XDECREF(eb_o); Py_XDECREF(db_o); Py_DECREF(before); Py_DECREF(old_sp); goto db_cleanup; }
        res = p11_run_impl(game, team, card, impl, targets, empty_args, kind, sd, eb_o, Py_None, db_o);
        Py_DECREF(eb_o); Py_DECREF(db_o);
        if (!res) { Py_DECREF(before); Py_DECREF(old_sp); goto db_cleanup; }
        Py_DECREF(res); res = NULL;
    }
    /* dealt = team.turn_damage - before */
    {
        PyObject *after = g(team, k_turn_damage);
        if (!after) { Py_DECREF(before); Py_DECREF(old_sp); goto db_cleanup; }
        PyObject *dealt = PyNumber_Subtract(after, before);
        Py_DECREF(after); Py_DECREF(before);
        if (!dealt) { Py_DECREF(old_sp); goto db_cleanup; }
        int dpos = PyObject_RichCompareBool(dealt, m_zero, Py_GT);
        if (dpos < 0) { Py_DECREF(dealt); Py_DECREF(old_sp); goto db_cleanup; }
        if (dpos) {
            PyObject *passives = (kit != Py_None && PyDict_Check(kit)) ? PyDict_GetItemString(kit, "passives") : NULL;
            if (passives) {
                PyObject *pseq = PySequence_Fast(passives, "passives");
                if (!pseq) { Py_DECREF(dealt); Py_DECREF(old_sp); goto db_cleanup; }
                Py_ssize_t pn = PySequence_Fast_GET_SIZE(pseq);
                for (Py_ssize_t pi = 0; pi < pn; pi++) {
                    PyObject *p = PySequence_Fast_GET_ITEM(pseq, pi);
                    PyObject *trig = PyDict_GetItemString(p, "trigger");
                    if (!trig || !p11_obj_eq_cstr(trig, "on_damage")) continue;
                    PyObject *pimpl = PyDict_GetItemString(p, "impl");
                    if (!pimpl) { PyErr_SetString(PyExc_KeyError, "impl"); Py_DECREF(pseq); Py_DECREF(dealt); Py_DECREF(old_sp); goto db_cleanup; }
                    PyObject *al = PyList_New(1);
                    PyObject *pass = p11_new_str("passive");
                    PyObject *pl = PyList_New(0);
                    if (!al || !pass || !pl) { Py_XDECREF(al); Py_XDECREF(pass); Py_XDECREF(pl); Py_DECREF(pseq); Py_DECREF(dealt); Py_DECREF(old_sp); goto db_cleanup; }
                    PyList_SET_ITEM(al, 0, Py_NewRef(dealt));
                    PyObject *rr = p11_run_impl(game, team, card, pimpl, targets, al, pass, Py_None, m_zero, Py_None, m_zero);
                    Py_DECREF(al); Py_DECREF(pass); Py_DECREF(pl);
                    if (!rr) { Py_DECREF(pseq); Py_DECREF(dealt); Py_DECREF(old_sp); goto db_cleanup; }
                    Py_DECREF(rr);
                }
                Py_DECREF(pseq);
            }
        }
        Py_DECREF(dealt);
    }
    /* 普攻附伤 / 鲨牙布 */
    {
        PyObject *bonus_add = p11_team_effect_sum(team, "BASIC_ADD");
        if (!bonus_add) { Py_DECREF(old_sp); goto db_cleanup; }
        int shark = p11_team_has_effect(team, "SHARKBOO");
        if (shark < 0) { Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
        int ttruth = PyObject_IsTrue(targets);
        int alive = 0;
        if (p11_get_bool_attr(team, k_alive, &alive) < 0) { Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
        int bpos = PyObject_IsTrue(bonus_add);
        if (bpos < 0) { Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
        if (ttruth > 0 && (bpos || shark) && alive) {
            PyObject *t0 = PySequence_GetItem(targets, 0);
            if (!t0) { Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
            int t0alive = 0;
            if (p11_get_bool_attr(t0, k_alive, &t0alive) < 0) { Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
            if (t0alive) {
                PyObject *tl = PyList_New(1);
                PyObject *dkind = p11_new_str("dot");
                PyObject *ctx2 = NULL;
                if (tl && dkind) { PyList_SET_ITEM(tl, 0, Py_NewRef(t0)); ctx2 = PyObject_CallFunctionObjArgs(g_ctx_type, game, team, card, dkind, Py_None, tl, NULL); }
                Py_XDECREF(tl); Py_XDECREF(dkind);
                if (!ctx2) { Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
                if (bpos) {
                    PyObject *msg = NULL;
                    if (acc_cstr(&msg, "  \xE2\x9C\xA6 普攻附加伤害 0+") < 0 || acc_obj(&msg, bonus_add) < 0 ||
                        acc_cstr(&msg, "+0") < 0) { Py_XDECREF(msg); Py_DECREF(ctx2); Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
                    if (say_and_free(game, msg) < 0) { Py_DECREF(ctx2); Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
                    PyObject *r = apply_packet_impl(game, ctx2, t0, m_zero, bonus_add, m_zero, 0);
                    if (!r) { Py_DECREF(ctx2); Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
                    Py_DECREF(r);
                }
                if (shark) {
                    int a2 = 0;
                    if (p11_get_bool_attr(t0, k_alive, &a2) < 0) { Py_DECREF(ctx2); Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
                    if (a2) {
                        PyObject *msg = NULL;
                        if (acc_cstr(&msg, "  \xF0\x9F\xA6\x88 鲨牙布协助攻击 0+1+0") < 0) { Py_XDECREF(msg); Py_DECREF(ctx2); Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
                        if (say_and_free(game, msg) < 0) { Py_DECREF(ctx2); Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
                        PyObject *r = apply_packet_impl(game, ctx2, t0, m_zero, m_one, m_zero, 0);
                        if (!r) { Py_DECREF(ctx2); Py_DECREF(t0); Py_DECREF(bonus_add); Py_DECREF(old_sp); goto db_cleanup; }
                        Py_DECREF(r);
                    }
                }
                Py_DECREF(ctx2);
            }
            Py_DECREF(t0);
        }
        Py_DECREF(bonus_add);
    }
    if (p11_inc_attr(card, k_basic_used) < 0 || p11_inc_attr(team, k_turn_basics) < 0) { Py_DECREF(old_sp); goto db_cleanup; }
    {
        PyObject *cn = g(card, k_name);
        PyObject *joined = p11_join_team_names(targets);
        if (!cn || !joined) { Py_XDECREF(cn); Py_XDECREF(joined); Py_DECREF(old_sp); goto db_cleanup; }
        PyObject *msg = NULL;
        if (acc_cstr(&msg, "  \xF0\x9F\x83\x8F ") < 0 || p11_add(&msg, cn) < 0 ||
            acc_cstr(&msg, " 普攻 → ") < 0 || p11_add(&msg, joined) < 0) {
            Py_XDECREF(msg); Py_DECREF(cn); Py_DECREF(joined); Py_DECREF(old_sp); goto db_cleanup;
        }
        Py_DECREF(cn); Py_DECREF(joined);
        if (say_and_free(game, msg) < 0) { Py_DECREF(old_sp); goto db_cleanup; }
    }
    {
        PyObject *nsp = g(team, k_sp);
        PyObject *dsp = nsp ? PyNumber_Subtract(nsp, old_sp) : NULL;
        Py_XDECREF(nsp);
        if (!dsp) { Py_DECREF(old_sp); goto db_cleanup; }
        int dtr = PyObject_IsTrue(dsp);
        if (dtr < 0) { Py_DECREF(dsp); Py_DECREF(old_sp); goto db_cleanup; }
        if (dtr) {
            PyObject *al = PyList_New(1);
            PyObject *tr = p11_new_str("on_sp_change");
            if (!al || !tr) { Py_XDECREF(al); Py_XDECREF(tr); Py_DECREF(dsp); Py_DECREF(old_sp); goto db_cleanup; }
            PyList_SET_ITEM(al, 0, dsp);
            int tp = p11_trigger_passives_full(game, team, tr, al, Py_None);
            Py_DECREF(al); Py_DECREF(tr);
            if (tp < 0) { Py_DECREF(old_sp); goto db_cleanup; }
        } else Py_DECREF(dsp);
    }
    Py_DECREF(old_sp);
    {
        int alive = 0, go = 0;
        if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) goto db_cleanup;
        if (alive && !go) {
            int ih = p11_is_heir(card);
            if (ih < 0) goto db_cleanup;
            PyObject *al = PyList_New(1);
            PyObject *tr = p11_new_str("on_ally_action");
            if (!al || !tr) { Py_XDECREF(al); Py_XDECREF(tr); goto db_cleanup; }
            PyList_SET_ITEM(al, 0, PyLong_FromLong(ih));
            int tp = p11_trigger_passives_full(game, team, tr, al, Py_None);
            Py_DECREF(al); Py_DECREF(tr);
            if (tp < 0) goto db_cleanup;
        }
    }
    ok = 1;
db_cleanup:
    Py_DECREF(kit); Py_DECREF(skills); Py_DECREF(kind);
    Py_XDECREF(impl); Py_XDECREF(targets); Py_XDECREF(empty_args);
    Py_DECREF(sd);
    if (ok) Py_RETURN_TRUE;
    return NULL;
}

/* targets or [] */
static PyObject *
p11_or_empty(PyObject *targets)
{
    if (targets && targets != Py_None) {
        int tr = PyObject_IsTrue(targets);
        if (tr < 0) return NULL;
        if (tr) return Py_NewRef(targets);
    }
    return PyList_New(0);
}

/* 取 kit(card.key).get("skills", {}).get(skill_name) */
static PyObject *
p11_skill_sd(PyObject *game, PyObject *card, PyObject *skill_name)
{
    PyObject *kit = kit_of(game, card);
    if (!kit) return NULL;
    PyObject *skills = NULL;
    if (kit != Py_None && PyDict_Check(kit)) {
        PyObject *sk = PyDict_GetItemString(kit, "skills");
        if (sk) skills = Py_NewRef(sk);
    }
    Py_DECREF(kit);
    if (!skills) Py_RETURN_NONE;
    PyObject *sd = NULL;
    if (PyDict_Check(skills)) {
        PyObject *v = PyDict_GetItemWithError(skills, skill_name);
        if (v) sd = Py_NewRef(v);
        else if (!PyErr_Occurred()) sd = Py_NewRef(Py_None);
    } else {
        PyObject *gv = PyObject_CallMethod(skills, "get", "OO", skill_name, Py_None);
        if (gv) sd = gv;
    }
    Py_DECREF(skills);
    return sd;
}

/* card.cooldowns.get(skill_name, 0) */
static PyObject *
p11_cooldown_get(PyObject *card, PyObject *skill_name)
{
    PyObject *cd = g(card, k_cooldowns);
    if (!cd) return NULL;
    PyObject *v = NULL;
    if (PyDict_Check(cd)) {
        v = PyDict_GetItemWithError(cd, skill_name);
        if (v) v = Py_NewRef(v);
        else if (!PyErr_Occurred()) v = Py_NewRef(m_zero);
    } else {
        v = PyObject_CallMethod(cd, "get", "OO", skill_name, m_zero);
    }
    Py_DECREF(cd);
    return v;
}

/* do_skill(self, team, card, skill_name="skill", targets=None, args=None, use_energy=0, recast=False) */
static PyObject *
p11_do_skill(PyObject *game, PyObject *team, PyObject *card, PyObject *skill_name,
             PyObject *targets_arg, PyObject *args_arg, PyObject *use_energy, int recast)
{
    PyObject *sd = p11_skill_sd(game, card, skill_name);
    PyObject *targets = NULL, *args = NULL, *cost = NULL, *old_sp = NULL;
    PyObject *kind_out = NULL, *before = NULL;
    long long cost_val = 0;
    int ok = 0, ret_false = 0;
    if (!sd) return NULL;
    if (sd == Py_None) { Py_DECREF(sd); Py_RETURN_FALSE; }
    int l5 = p11_team_has_effect(team, "LOCK5");
    if (l5 < 0) goto ds_cleanup;
    if (l5) {
        PyObject *stars = g(card, k_stars);
        if (!stars) goto ds_cleanup;
        int ge5 = PyObject_RichCompareBool(stars, m_five, Py_GE);
        Py_DECREF(stars);
        if (ge5 < 0) goto ds_cleanup;
        if (ge5) { ret_false = 1; goto ds_cleanup; }
    }
    {
        int rq = p11_req_ok(team, sd);
        if (rq < 0) goto ds_cleanup;
        if (!rq) { ret_false = 1; goto ds_cleanup; }
    }
    if (recast) {
        PyObject *jg = p11_team_effect_sum(team, "JUNGONG");
        if (!jg) goto ds_cleanup;
        int lt = PyObject_RichCompareBool(jg, m_six, Py_LT);
        Py_DECREF(jg);
        if (lt < 0) goto ds_cleanup;
        if (lt) { ret_false = 1; goto ds_cleanup; }
    } else {
        PyObject *cdo = p11_cooldown_get(card, skill_name);
        if (!cdo) goto ds_cleanup;
        int gt = PyObject_RichCompareBool(cdo, m_zero, Py_GT);
        Py_DECREF(cdo);
        if (gt < 0) goto ds_cleanup;
        if (gt) { ret_false = 1; goto ds_cleanup; }
    }
    long long uses = 1;
    {
        PyObject *uo = p11_dget(sd, "uses_per_turn");
        if (uo) {
            PyObject *ui = p11_int_obj(uo);
            Py_DECREF(uo);
            if (!ui) goto ds_cleanup;
            uses = PyLong_AsLongLong(ui);
            Py_DECREF(ui);
            if (uses == -1 && PyErr_Occurred()) goto ds_cleanup;
        }
    }
    {
        PyObject *ck = g(card, k_key);
        if (!ck) goto ds_cleanup;
        int is_sw = p11_obj_eq_cstr(ck, "silverwolf999");
        Py_DECREF(ck);
        if (is_sw) {
            int fm = p11_team_has_effect(team, "FORM");
            if (fm < 0) goto ds_cleanup;
            if (fm) {
                PyObject *ft = p11_form_tier(team);
                if (!ft) goto ds_cleanup;
                int ge2 = PyObject_RichCompareBool(ft, m_two, Py_GE);
                Py_DECREF(ft);
                if (ge2 < 0) goto ds_cleanup;
                if (ge2 && p11_obj_eq_cstr(skill_name, "skill")) uses = 3;
            }
        }
    }
    if (!recast) {
        PyObject *su = g(card, k_skill_used);
        if (!su) goto ds_cleanup;
        PyObject *uses_o = p11_new_int(uses);
        int ge = uses_o ? PyObject_RichCompareBool(su, uses_o, Py_GE) : -1;
        Py_XDECREF(uses_o); Py_DECREF(su);
        if (ge < 0) goto ds_cleanup;
        if (ge) { ret_false = 1; goto ds_cleanup; }
    }
    long long needs = 0;
    {
        PyObject *no = p11_dget(sd, "needs");
        if (no) {
            PyObject *ni = p11_int_obj(no);
            Py_DECREF(no);
            if (!ni) goto ds_cleanup;
            needs = PyLong_AsLongLong(ni);
            Py_DECREF(ni);
            if (needs == -1 && PyErr_Occurred()) goto ds_cleanup;
        } else {
            PyObject *ko = p11_dget(sd, "kind");
            int is_skill = ko ? p11_obj_eq_cstr(ko, "skill") : 0;
            Py_XDECREF(ko);
            needs = is_skill ? 1 : 0;
        }
    }
    if (!targets_arg || targets_arg == Py_None) {
        PyObject *needs_o = p11_new_int(needs);
        if (!needs_o) goto ds_cleanup;
        PyObject *ts = p11_dget(sd, "target_self");
        int ts_truth = ts ? PyObject_IsTrue(ts) : 0;
        Py_XDECREF(ts);
        if (ts_truth < 0) { Py_DECREF(needs_o); goto ds_cleanup; }
        targets = p11_choose_targets(game, team, needs_o, ts_truth ? 1 : 0);
        Py_DECREF(needs_o);
        if (!targets) goto ds_cleanup;
    } else {
        targets = Py_NewRef(targets_arg);
    }
    if (needs > 0) {
        int tt = PyObject_IsTrue(targets);
        if (tt < 0) goto ds_cleanup;
        if (!tt) { ret_false = 1; goto ds_cleanup; }
    }
    {
        PyObject *te = p11_or_empty(targets);
        if (!te) goto ds_cleanup;
        args = p11_resolve_args(game, team, card, sd, te, args_arg);
        Py_DECREF(te);
        if (!args) goto ds_cleanup;
    }
    /* cost */
    {
        PyObject *cost_o = p11_dget(sd, "sp_cost");
        if (!cost_o) { cost_o = p11_new_int(1); if (!cost_o) goto ds_cleanup; }
        cost_val = 0;
        if (PyList_Check(cost_o)) {
            Py_ssize_t an = PyList_GET_SIZE(args);
            int chose = 0;
            if (an > 0) {
                PyObject *a0 = PyList_GET_ITEM(args, 0);
                int in = list_contains_impl(cost_o, a0);
                if (in < 0) { Py_DECREF(cost_o); goto ds_cleanup; }
                if (in) {
                    PyObject *ci = p11_int_obj(a0);
                    if (!ci) { Py_DECREF(cost_o); goto ds_cleanup; }
                    cost_val = PyLong_AsLongLong(ci);
                    Py_DECREF(ci);
                    if (cost_val == -1 && PyErr_Occurred()) { Py_DECREF(cost_o); goto ds_cleanup; }
                    chose = 1;
                }
            }
            if (!chose) {
                if (PyList_GET_SIZE(cost_o) == 0) { Py_DECREF(cost_o); PyErr_SetString(PyExc_IndexError, "cost"); goto ds_cleanup; }
                PyObject *c0 = p11_int_obj(PyList_GET_ITEM(cost_o, 0));
                if (!c0) { Py_DECREF(cost_o); goto ds_cleanup; }
                cost_val = PyLong_AsLongLong(c0);
                Py_DECREF(c0);
                if (cost_val == -1 && PyErr_Occurred()) { Py_DECREF(cost_o); goto ds_cleanup; }
                PyObject *cvo = p11_new_int(cost_val);
                PyObject *nl = PyList_New(0);
                if (!cvo || !nl) { Py_XDECREF(cvo); Py_XDECREF(nl); Py_DECREF(cost_o); goto ds_cleanup; }
                int ap1 = PyList_Append(nl, cvo);
                Py_DECREF(cvo);
                int ap2 = ap1 < 0 ? -1 : list_extend_fast(nl, args);
                if (ap2 < 0) { Py_DECREF(nl); Py_DECREF(cost_o); goto ds_cleanup; }
                Py_DECREF(args); args = nl;
            }
        } else {
            PyObject *ci = p11_int_obj(cost_o);
            if (!ci) { Py_DECREF(cost_o); goto ds_cleanup; }
            cost_val = PyLong_AsLongLong(ci);
            Py_DECREF(ci);
            if (cost_val == -1 && PyErr_Occurred()) { Py_DECREF(cost_o); goto ds_cleanup; }
        }
        Py_DECREF(cost_o);
        PyObject *spv = g(team, k_sp);
        if (!spv) goto ds_cleanup;
        PyObject *cvo = p11_new_int(cost_val);
        int lt = cvo ? PyObject_RichCompareBool(spv, cvo, Py_LT) : -1;
        Py_XDECREF(cvo);
        if (lt < 0) { Py_DECREF(spv); goto ds_cleanup; }
        if (lt) { Py_DECREF(spv); ret_false = 1; goto ds_cleanup; }
        old_sp = spv; /* 保留旧值引用 */
    }
    /* team.sp -= cost_val */
    {
        PyObject *cvo = p11_new_int(cost_val);
        PyObject *nsp = cvo ? PyNumber_Subtract(old_sp, cvo) : NULL;
        Py_XDECREF(cvo);
        if (!nsp) goto ds_cleanup;
        int sr = PyObject_SetAttr(team, k_sp, nsp);
        Py_DECREF(nsp);
        if (sr < 0) goto ds_cleanup;
    }
    if (p11_gain_strange_energy(team) < 0) goto ds_cleanup;
    {
        PyObject *u = p11_use_strange_energy(game, team, use_energy);
        if (!u) goto ds_cleanup;
        Py_DECREF(u);
    }
    {
        PyObject *eo = p11_dget(sd, "energy");
        if (!eo) { eo = p11_new_int(0); if (!eo) goto ds_cleanup; }
        int ge = p11_gain_energy(game, team, card, eo);
        Py_DECREF(eo);
        if (ge < 0) goto ds_cleanup;
    }
    {
        PyObject *consume = p11_dget(sd, "consume");
        if (consume) {
            int rc = p11_consume_effect(team, consume);
            Py_DECREF(consume);
            if (rc < 0) goto ds_cleanup;
        }
    }
    before = g(team, k_turn_damage);
    if (!before) goto ds_cleanup;
    long long digit_bonus = 0;
    {
        PyObject *ck = g(card, k_key);
        if (!ck) goto ds_cleanup;
        int is_sw = p11_obj_eq_cstr(ck, "silverwolf999");
        Py_DECREF(ck);
        if (is_sw) {
            int fm = p11_team_has_effect(team, "FORM");
            if (fm < 0) goto ds_cleanup;
            if (fm) digit_bonus = 3;
        }
    }
    {
        PyObject *te = p11_or_empty(targets);
        PyObject *impl = te ? p11_sd_impl(sd) : NULL;
        PyObject *kdo = impl ? p11_dget(sd, "kind") : NULL;
        PyObject *kstr = kdo ? Py_NewRef(kdo) : p11_new_str("skill");
        PyObject *dbo = p11_new_int(digit_bonus);
        PyObject *rr = NULL;
        if (te && impl && kstr && dbo) {
            rr = p11_run_impl(game, team, card, impl, te, args, kstr, sd, m_zero, Py_None, dbo);
        }
        Py_XDECREF(te); Py_XDECREF(impl); Py_XDECREF(kdo); Py_XDECREF(kstr); Py_XDECREF(dbo);
        if (!rr) goto ds_cleanup;
        Py_DECREF(rr);
    }
    if (p11_inc_attr(card, k_skill_used) < 0 || p11_inc_attr(team, k_turn_skills) < 0) goto ds_cleanup;
    {
        int carn = p11_team_has_effect(team, "CARNIVAL");
        if (carn < 0) goto ds_cleanup;
        if (carn) {
            int alive = 0;
            if (p11_get_bool_attr(team, k_alive, &alive) < 0) goto ds_cleanup;
            if (alive && p11_inc_attr(card, k_extra_basic) < 0) goto ds_cleanup;
        }
    }
    {
        PyObject *cdo = p11_dget(sd, "cooldown");
        if (cdo) {
            int tr = PyObject_IsTrue(cdo);
            if (tr < 0) { Py_DECREF(cdo); goto ds_cleanup; }
            if (tr) {
                PyObject *ci = p11_int_obj(cdo);
                Py_DECREF(cdo);
                if (!ci) goto ds_cleanup;
                PyObject *cd = g(card, k_cooldowns);
                if (!cd) { Py_DECREF(ci); goto ds_cleanup; }
                int sr;
                if (PyDict_Check(cd)) sr = PyDict_SetItem(cd, skill_name, ci);
                else sr = PyObject_SetItem(cd, skill_name, ci);
                Py_DECREF(cd); Py_DECREF(ci);
                if (sr < 0) goto ds_cleanup;
            } else Py_DECREF(cdo);
        }
    }
    /* dealt = team.turn_damage - before */
    {
        PyObject *after = g(team, k_turn_damage);
        if (!after) goto ds_cleanup;
        PyObject *dealt = PyNumber_Subtract(after, before);
        Py_DECREF(after); Py_DECREF(before); before = NULL;
        if (!dealt) goto ds_cleanup;
        int dpos = PyObject_RichCompareBool(dealt, m_zero, Py_GT);
        if (dpos < 0) { Py_DECREF(dealt); goto ds_cleanup; }
        if (dpos) {
            PyObject *kit2 = kit_of(game, card);
            if (!kit2) { Py_DECREF(dealt); goto ds_cleanup; }
            PyObject *passives = (kit2 != Py_None && PyDict_Check(kit2)) ? PyDict_GetItemString(kit2, "passives") : NULL;
            if (passives) {
                PyObject *pseq = PySequence_Fast(passives, "passives");
                Py_DECREF(kit2);
                if (!pseq) { Py_DECREF(dealt); goto ds_cleanup; }
                Py_ssize_t pn = PySequence_Fast_GET_SIZE(pseq);
                for (Py_ssize_t pi = 0; pi < pn; pi++) {
                    PyObject *p = PySequence_Fast_GET_ITEM(pseq, pi);
                    PyObject *trig = PyDict_GetItemString(p, "trigger");
                    if (!trig || !p11_obj_eq_cstr(trig, "on_damage")) continue;
                    PyObject *pimpl = PyDict_GetItemString(p, "impl");
                    if (!pimpl) { PyErr_SetString(PyExc_KeyError, "impl"); Py_DECREF(pseq); Py_DECREF(dealt); goto ds_cleanup; }
                    PyObject *te = p11_or_empty(targets);
                    PyObject *al = PyList_New(1);
                    PyObject *pass = p11_new_str("passive");
                    if (!te || !al || !pass) { Py_XDECREF(te); Py_XDECREF(al); Py_XDECREF(pass); Py_DECREF(pseq); Py_DECREF(dealt); goto ds_cleanup; }
                    PyList_SET_ITEM(al, 0, Py_NewRef(dealt));
                    PyObject *rr = p11_run_impl(game, team, card, pimpl, te, al, pass, Py_None, m_zero, Py_None, m_zero);
                    Py_DECREF(te); Py_DECREF(al); Py_DECREF(pass);
                    if (!rr) { Py_DECREF(pseq); Py_DECREF(dealt); goto ds_cleanup; }
                    Py_DECREF(rr);
                }
                Py_DECREF(pseq);
            } else Py_DECREF(kit2);
        }
        Py_DECREF(dealt);
    }
    /* say */
    {
        PyObject *cn = g(card, k_name);
        PyObject *sdn = p11_dget(sd, "name");
        if (!sdn) { sdn = Py_NewRef(skill_name); }
        if (!cn || !sdn) { Py_XDECREF(cn); Py_XDECREF(sdn); goto ds_cleanup; }
        int tptruth = PyObject_IsTrue(targets);
        PyObject *joined = NULL;
        if (tptruth > 0) joined = p11_join_team_names(targets);
        else joined = p11_new_str("—");
        PyObject *msg = NULL;
        if (!joined || acc_cstr(&msg, "  \xE2\x9A\xA1 ") < 0 || p11_add(&msg, cn) < 0 ||
            acc_cstr(&msg, " 使用「") < 0 || p11_add(&msg, sdn) < 0 ||
            acc_cstr(&msg, "」 → ") < 0 || p11_add(&msg, joined) < 0) {
            Py_XDECREF(msg); Py_XDECREF(joined); Py_DECREF(cn); Py_DECREF(sdn); goto ds_cleanup;
        }
        Py_DECREF(cn); Py_DECREF(sdn); Py_DECREF(joined);
        if (say_and_free(game, msg) < 0) goto ds_cleanup;
    }
    /* delta_sp */
    {
        PyObject *nsp = g(team, k_sp);
        PyObject *dsp = nsp ? PyNumber_Subtract(nsp, old_sp) : NULL;
        Py_XDECREF(nsp);
        if (!dsp) goto ds_cleanup;
        int dtr = PyObject_IsTrue(dsp);
        if (dtr < 0) { Py_DECREF(dsp); goto ds_cleanup; }
        if (dtr) {
            int alive = 0;
            if (p11_get_bool_attr(team, k_alive, &alive) < 0) { Py_DECREF(dsp); goto ds_cleanup; }
            if (alive) {
                PyObject *al = PyList_New(1);
                PyObject *tr = p11_new_str("on_sp_change");
                if (!al || !tr) { Py_XDECREF(al); Py_XDECREF(tr); Py_DECREF(dsp); goto ds_cleanup; }
                PyList_SET_ITEM(al, 0, dsp);
                int tp = p11_trigger_passives_full(game, team, tr, al, Py_None);
                Py_DECREF(al); Py_DECREF(tr);
                if (tp < 0) goto ds_cleanup;
            } else Py_DECREF(dsp);
        } else Py_DECREF(dsp);
    }
    if (recast) {
        int alive = 0;
        if (p11_get_bool_attr(team, k_alive, &alive) < 0) goto ds_cleanup;
        if (alive) {
            if (p11_team_clear_effects(team, "JUNGONG") < 0) goto ds_cleanup;
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xE2\x9A\x94 军工清空（重放战绩）") < 0) { Py_XDECREF(msg); goto ds_cleanup; }
            if (say_and_free(game, msg) < 0) goto ds_cleanup;
        }
    }
    {
        int alive = 0, go = 0;
        if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) goto ds_cleanup;
        if (alive && !go) {
            int ih = p11_is_heir(card);
            if (ih < 0) goto ds_cleanup;
            PyObject *al = PyList_New(1);
            PyObject *tr = p11_new_str("on_ally_action");
            if (!al || !tr) { Py_XDECREF(al); Py_XDECREF(tr); goto ds_cleanup; }
            PyList_SET_ITEM(al, 0, PyLong_FromLong(ih));
            int tp = p11_trigger_passives_full(game, team, tr, al, Py_None);
            Py_DECREF(al); Py_DECREF(tr);
            if (tp < 0) goto ds_cleanup;
        }
    }
    ok = 1;
ds_cleanup:
    Py_XDECREF(sd); Py_XDECREF(targets); Py_XDECREF(args); Py_XDECREF(cost);
    Py_XDECREF(old_sp); Py_XDECREF(kind_out); Py_XDECREF(before);
    if (ok) Py_RETURN_TRUE;
    if (ret_false) Py_RETURN_FALSE;
    return NULL;
}

/* do_ult(self, team, card, targets=None, args=None, use_energy=0) -> bool */
static PyObject *
p11_do_ult(PyObject *game, PyObject *team, PyObject *card, PyObject *targets_arg,
           PyObject *args_arg, PyObject *use_energy)
{
    PyObject *ultnm = p11_new_str("ult");
    PyObject *sd = ultnm ? p11_skill_sd(game, card, ultnm) : NULL;
    Py_XDECREF(ultnm);
    PyObject *targets = NULL, *args = NULL, *before_energy = NULL, *pre_et = NULL;
    int ok = 0, ret_false = 0;
    if (!sd) return NULL;
    if (sd == Py_None) { Py_DECREF(sd); Py_RETURN_FALSE; }
    {
        PyObject *av[2] = {team, card};
        PyObject *ur = gm_ult_ready(game, av, 2, NULL);
        if (!ur) goto du_cleanup;
        int u = PyObject_IsTrue(ur);
        Py_DECREF(ur);
        if (u < 0) goto du_cleanup;
        if (!u) { ret_false = 1; goto du_cleanup; }
    }
    long long needs = 0;
    {
        PyObject *no = p11_dget(sd, "needs");
        if (no) {
            PyObject *ni = p11_int_obj(no);
            Py_DECREF(no);
            if (!ni) goto du_cleanup;
            needs = PyLong_AsLongLong(ni);
            Py_DECREF(ni);
            if (needs == -1 && PyErr_Occurred()) goto du_cleanup;
        }
    }
    if (!targets_arg || targets_arg == Py_None) {
        PyObject *no = p11_new_int(needs);
        if (!no) goto du_cleanup;
        targets = p11_choose_targets(game, team, no, 0);
        Py_DECREF(no);
        if (!targets) goto du_cleanup;
    } else {
        targets = Py_NewRef(targets_arg);
    }
    if (needs > 0) {
        int tt = PyObject_IsTrue(targets);
        if (tt < 0) goto du_cleanup;
        if (!tt) { ret_false = 1; goto du_cleanup; }
    }
    {
        PyObject *te = p11_or_empty(targets);
        if (!te) goto du_cleanup;
        args = p11_resolve_args(game, team, card, sd, te, args_arg);
        Py_DECREF(te);
        if (!args) goto du_cleanup;
    }
    before_energy = g(card, k_energy);
    pre_et = g(team, k_extra_turns);
    if (!before_energy || !pre_et) goto du_cleanup;
    PyObject *ready = g(game, k_extra_ready);
    if (!ready) goto du_cleanup;
    int pre_in = list_contains_impl(ready, team);
    Py_DECREF(ready);
    if (pre_in < 0) goto du_cleanup;
    if (p11_gain_strange_energy(team) < 0) goto du_cleanup;
    {
        PyObject *u = p11_use_strange_energy(game, team, use_energy);
        if (!u) goto du_cleanup;
        Py_DECREF(u);
    }
    {
        PyObject *impl = p11_sd_impl(sd);
        PyObject *te = impl ? p11_or_empty(targets) : NULL;
        PyObject *ultstr = p11_new_str("ult");
        PyObject *rr = (impl && te && ultstr) ?
            p11_run_impl(game, team, card, impl, te, args, ultstr, sd, m_zero, Py_None, m_zero) : NULL;
        Py_XDECREF(impl); Py_XDECREF(te); Py_XDECREF(ultstr);
        if (!rr) goto du_cleanup;
        Py_DECREF(rr);
    }
    {
        PyObject *mode = gm_energy_mode(game, (PyObject *const[]){card}, 1, NULL);
        if (!mode) goto du_cleanup;
        if (p11_obj_eq_cstr(mode, "normal")) {
            PyObject *ea = p11_dget(sd, "energy_after");
            if (!ea) ea = PyLong_FromLong(5);
            PyObject *eaf = ea ? PyNumber_Float(ea) : NULL;
            Py_XDECREF(ea);
            if (!eaf) { Py_DECREF(mode); goto du_cleanup; }
            int sr = PyObject_SetAttr(card, k_energy, eaf);
            Py_DECREF(eaf);
            if (sr < 0) { Py_DECREF(mode); goto du_cleanup; }
        } else if (p11_obj_eq_cstr(mode, "charge")) {
            PyObject *fz = PyFloat_FromDouble(0.0);
            int sr = fz ? PyObject_SetAttr(card, k_energy, fz) : -1;
            Py_XDECREF(fz);
            if (sr < 0) { Py_DECREF(mode); goto du_cleanup; }
        }
        Py_DECREF(mode);
    }
    {
        PyObject *ck = g(card, k_key);
        if (!ck) goto du_cleanup;
        int is_sw = p11_obj_eq_cstr(ck, "silverwolf999");
        Py_DECREF(ck);
        if (is_sw) {
            PyObject *hundred = p11_new_int(100);
            PyObject *fl = hundred ? PyNumber_FloorDivide(before_energy, hundred) : NULL;
            Py_XDECREF(hundred);
            if (!fl) goto du_cleanup;
            PyObject *ei = p11_int_obj(fl);
            Py_DECREF(fl);
            if (!ei) goto du_cleanup;
            long long ev = PyLong_AsLongLong(ei);
            Py_DECREF(ei);
            if (ev == -1 && PyErr_Occurred()) goto du_cleanup;
            if (ev >= 5) {
                PyObject *deck = g(game, k_deck);
                PyObject *take = PyList_New(0);
                PyObject *keep = PyList_New(0);
                if (!deck || !take || !keep) { Py_XDECREF(deck); Py_XDECREF(take); Py_XDECREF(keep); goto du_cleanup; }
                Py_ssize_t dn = PyObject_Length(deck);
                for (Py_ssize_t i = 0; i < dn; i++) {
                    PyObject *c = PySequence_GetItem(deck, i);
                    if (!c) { Py_DECREF(deck); Py_DECREF(take); Py_DECREF(keep); goto du_cleanup; }
                    PyObject *stars = g(c, k_stars);
                    int ge5 = stars ? PyObject_RichCompareBool(stars, m_five, Py_GE) : -1;
                    Py_XDECREF(stars);
                    if (ge5 < 0) { Py_DECREF(c); Py_DECREF(deck); Py_DECREF(take); Py_DECREF(keep); goto du_cleanup; }
                    int ap = PyList_Append(ge5 ? take : keep, c);
                    Py_DECREF(c);
                    if (ap < 0) { Py_DECREF(deck); Py_DECREF(take); Py_DECREF(keep); goto du_cleanup; }
                }
                Py_DECREF(deck);
                if (PyList_GET_SIZE(take) > 0) {
                    int sr = PyObject_SetAttr(game, k_deck, keep);
                    if (sr < 0) { Py_DECREF(take); Py_DECREF(keep); goto du_cleanup; }
                    PyObject *hand = g(team, k_hand);
                    if (!hand) { Py_DECREF(take); Py_DECREF(keep); goto du_cleanup; }
                    int ex = list_extend_fast(hand, take);
                    Py_DECREF(hand);
                    if (ex < 0) { Py_DECREF(take); Py_DECREF(keep); goto du_cleanup; }
                    PyObject *gr = on_team_gain_cards_impl(game, team, take);
                    if (!gr) { Py_DECREF(take); Py_DECREF(keep); goto du_cleanup; }
                    Py_DECREF(gr);
                    PyObject *msg = NULL;
                    if (acc_cstr(&msg, "  \xE2\xAD\x90 狼尊从牌堆抽取了 ") < 0 ||
                        acc_ll(&msg, (long long)PyList_GET_SIZE(take)) < 0 ||
                        acc_cstr(&msg, " 张五星角色") < 0) {
                        Py_XDECREF(msg); Py_DECREF(take); Py_DECREF(keep); goto du_cleanup;
                    }
                    if (say_and_free(game, msg) < 0) { Py_DECREF(take); Py_DECREF(keep); goto du_cleanup; }
                } else {
                    Py_DECREF(keep);
                }
                Py_DECREF(take);
                if (PyObject_SetAttr(team, k_no_discard, Py_True) < 0) goto du_cleanup;
                PyObject *msg2 = NULL;
                if (acc_cstr(&msg2, "  \xE2\xAD\x90 狼尊：此后回合结束永久无需弃牌") < 0) { Py_XDECREF(msg2); goto du_cleanup; }
                if (say_and_free(game, msg2) < 0) goto du_cleanup;
            }
        }
    }
    /* 释放终结技提示 */
    {
        PyObject *cn = g(card, k_name);
        PyObject *sdn = p11_dget(sd, "name");
        if (!sdn) sdn = p11_new_str("终结技");
        if (!cn || !sdn) { Py_XDECREF(cn); Py_XDECREF(sdn); goto du_cleanup; }
        PyObject *msg = NULL;
        if (acc_cstr(&msg, "  \xF0\x9F\x8C\x9F ") < 0 || p11_add(&msg, cn) < 0 ||
            acc_cstr(&msg, " 释放终结技「") < 0 || p11_add(&msg, sdn) < 0 ||
            acc_cstr(&msg, "」") < 0) {
            Py_XDECREF(msg); Py_DECREF(cn); Py_DECREF(sdn); goto du_cleanup;
        }
        Py_DECREF(cn); Py_DECREF(sdn);
        if (say_and_free(game, msg) < 0) goto du_cleanup;
    }
    /* 连携攻击 */
    {
        PyObject *kit = kit_of(game, card);
        if (!kit) goto du_cleanup;
        PyObject *chain = (kit != Py_None && PyDict_Check(kit)) ? PyDict_GetItemString(kit, "chain") : NULL;
        if (chain) Py_INCREF(chain);
        Py_DECREF(kit);
        int ctr = chain ? PyObject_IsTrue(chain) : 0;
        if (ctr < 0) { Py_XDECREF(chain); goto du_cleanup; }
        if (ctr) {
            int alive = 0, go = 0;
            if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) { Py_DECREF(chain); goto du_cleanup; }
            if (alive && !go) {
                PyObject *partner_k = PyDict_GetItemString(chain, "partner");
                if (!partner_k) { Py_DECREF(chain); PyErr_SetString(PyExc_KeyError, "partner"); goto du_cleanup; }
                PyObject *hand = g(team, k_hand);
                if (!hand) { Py_DECREF(chain); goto du_cleanup; }
                PyObject *partner = NULL;
                Py_ssize_t hn = PyObject_Length(hand);
                for (Py_ssize_t i = 0; i < hn && !partner; i++) {
                    PyObject *c = PySequence_GetItem(hand, i);
                    if (!c) { Py_DECREF(hand); Py_DECREF(chain); goto du_cleanup; }
                    PyObject *ck = g(c, k_key);
                    int eq = ck ? ((ck == partner_k) ? 1 : PyObject_RichCompareBool(ck, partner_k, Py_EQ)) : -1;
                    Py_XDECREF(ck);
                    if (eq < 0) { Py_DECREF(c); Py_DECREF(hand); Py_DECREF(chain); goto du_cleanup; }
                    if (eq && c != card) partner = c;
                    else Py_DECREF(c);
                }
                Py_DECREF(hand);
                if (partner) {
                    PyObject *cn = g(card, k_name), *pn = g(partner, k_name);
                    if (cn && pn) {
                        PyObject *msg = NULL;
                        if (acc_cstr(&msg, "  \xE2\x9B\x93 ") < 0 || p11_add(&msg, cn) < 0 ||
                            acc_cstr(&msg, " 与 ") < 0 || p11_add(&msg, pn) < 0 ||
                            acc_cstr(&msg, " 触发连携攻击！") < 0) {
                            Py_XDECREF(msg); Py_DECREF(cn); Py_DECREF(pn); Py_DECREF(partner); Py_DECREF(chain); goto du_cleanup;
                        }
                        Py_DECREF(cn); Py_DECREF(pn);
                        if (say_and_free(game, msg) < 0) { Py_DECREF(partner); Py_DECREF(chain); goto du_cleanup; }
                    } else { Py_XDECREF(cn); Py_XDECREF(pn); }
                    Py_DECREF(partner);
                    if (p11_gain_strange_energy(team) < 0) { Py_DECREF(chain); goto du_cleanup; }
                    PyObject *cimpl = PyDict_GetItemString(chain, "impl");
                    if (!cimpl) { Py_DECREF(chain); PyErr_SetString(PyExc_KeyError, "impl"); goto du_cleanup; }
                    PyObject *el = PyList_New(0), *al = PyList_New(0), *ks = p11_new_str("ult");
                    PyObject *rr = (el && al && ks) ?
                        p11_run_impl(game, team, card, cimpl, el, al, ks, Py_None, m_zero, Py_None, m_zero) : NULL;
                    Py_XDECREF(el); Py_XDECREF(al); Py_XDECREF(ks);
                    if (!rr) { Py_DECREF(chain); goto du_cleanup; }
                    Py_DECREF(rr);
                }
            }
        }
        Py_XDECREF(chain);
    }
    /* 刻律德菈：嵌套额外回合 */
    {
        PyObject *ck = g(card, k_key);
        if (!ck) goto du_cleanup;
        int is_c = p11_obj_eq_cstr(ck, "cerydra");
        Py_DECREF(ck);
        if (is_c) {
            int alive = 0, go = 0;
            if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) goto du_cleanup;
            if (alive && !go) {
                PyObject *et = g(team, k_extra_turns);
                if (!et) goto du_cleanup;
                int gt = PyObject_RichCompareBool(et, pre_et, Py_GT);
                if (gt < 0) { Py_DECREF(et); goto du_cleanup; }
                if (gt) {
                    PyObject *net = PyNumber_Subtract(et, m_one);
                    if (!net) { Py_DECREF(et); goto du_cleanup; }
                    int sr = PyObject_SetAttr(team, k_extra_turns, net);
                    Py_DECREF(net);
                    if (sr < 0) { Py_DECREF(et); goto du_cleanup; }
                    if (!pre_in) {
                        PyObject *ready2 = g(game, k_extra_ready);
                        if (!ready2) { Py_DECREF(et); goto du_cleanup; }
                        int has = list_contains_impl(ready2, team);
                        if (has < 0) { Py_DECREF(ready2); Py_DECREF(et); goto du_cleanup; }
                        if (has) {
                            if (py_list_remove(ready2, team) < 0) { Py_DECREF(ready2); Py_DECREF(et); goto du_cleanup; }
                        }
                        Py_DECREF(ready2);
                    }
                    Py_DECREF(et);
                    if (p11_nested_run(game, team) < 0) goto du_cleanup;
                } else {
                    Py_DECREF(et);
                }
            }
        }
    }
    ok = 1;
du_cleanup:
    Py_XDECREF(sd); Py_XDECREF(targets); Py_XDECREF(args);
    Py_XDECREF(before_energy); Py_XDECREF(pre_et);
    if (ok) Py_RETURN_TRUE;
    if (ret_false) Py_RETURN_FALSE;
    return NULL;
}

static PyObject *
p11_filter_by_key(PyObject *lst, const char *key)
{
    PyObject *seq = PySequence_Fast(lst, "list");
    if (!seq) return NULL;
    PyObject *out = PyList_New(0);
    if (!out) { Py_DECREF(seq); return NULL; }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PySequence_Fast_GET_ITEM(seq, i);
        int is = p11_attr_eq_cstr(e, k_key, key);
        if (is < 0) { Py_DECREF(out); Py_DECREF(seq); return NULL; }
        if (is) { if (PyList_Append(out, e) < 0) { Py_DECREF(out); Py_DECREF(seq); return NULL; } }
    }
    Py_DECREF(seq);
    return out;
}

static PyObject *
p11_pop0(PyObject *lst)
{
    if (!PyList_Check(lst)) return PyObject_CallMethod(lst, "pop", "i", 0);
    if (PyList_GET_SIZE(lst) == 0) { PyErr_SetString(PyExc_IndexError, "pop from empty list"); return NULL; }
    PyObject *it = Py_NewRef(PyList_GET_ITEM(lst, 0));
    if (PySequence_DelItem(lst, 0) < 0) { Py_DECREF(it); return NULL; }
    return it;
}

/* end_turn(self, team, is_extra=False) */
static int
p11_end_turn(PyObject *game, PyObject *team, int is_extra)
{
    PyObject *tn = g(team, k_name);
    if (!tn) return -1;
    /* 归还原暂移手牌 */
    {
        PyObject *lr = g(team, k_limbo_return);
        if (!lr) { Py_DECREF(tn); return -1; }
        int tr = PyObject_IsTrue(lr);
        if (tr < 0) { Py_DECREF(lr); Py_DECREF(tn); return -1; }
        if (tr) {
            Py_ssize_t n = PyObject_Length(lr);
            PyObject *hand = g(team, k_hand);
            if (n < 0 || !hand) { Py_XDECREF(hand); Py_DECREF(lr); Py_DECREF(tn); return -1; }
            int rc = list_extend_fast(hand, lr);
            Py_DECREF(hand);
            if (rc < 0) { Py_DECREF(lr); Py_DECREF(tn); return -1; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xE2\x86\xA9 ") < 0 || p11_add(&msg, tn) < 0 ||
                acc_cstr(&msg, " 收回暂移的 ") < 0 || acc_ll(&msg, (long long)n) < 0 ||
                acc_cstr(&msg, " 张牌") < 0) {
                Py_XDECREF(msg); Py_DECREF(lr); Py_DECREF(tn); return -1;
            }
            if (say_and_free(game, msg) < 0) { Py_DECREF(lr); Py_DECREF(tn); return -1; }
            if (p11_list_clear(lr) < 0) { Py_DECREF(lr); Py_DECREF(tn); return -1; }
        }
        Py_DECREF(lr);
    }
    /* 星穹列车撞击 */
    {
        PyObject *effects = g(team, k_effects);
        if (!effects) { Py_DECREF(tn); return -1; }
        PyObject *trains = p11_filter_by_key(effects, "ASTRAL_TRAIN");
        Py_DECREF(effects);
        if (!trains) { Py_DECREF(tn); return -1; }
        Py_ssize_t trn = PyList_GET_SIZE(trains);
        for (Py_ssize_t i = 0; i < trn; i++) {
            PyObject *e = PyList_GET_ITEM(trains, i);
            int alive = 0, go = 0;
            if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) { Py_DECREF(trains); Py_DECREF(tn); return -1; }
            if (!alive || go) break;
            PyObject *suid = g(e, k_source_uid);
            if (!suid) { Py_DECREF(trains); Py_DECREF(tn); return -1; }
            PyObject *src_card = p11_card_by_uid(team, suid);
            Py_DECREF(suid);
            if (!src_card) { Py_DECREF(trains); Py_DECREF(tn); return -1; }
            if (src_card == Py_None) {
                Py_DECREF(src_card); src_card = NULL;
                PyObject *hand = g(team, k_hand);
                if (!hand) { Py_DECREF(trains); Py_DECREF(tn); return -1; }
                int ht = PyObject_IsTrue(hand);
                if (ht < 0) { Py_DECREF(hand); Py_DECREF(trains); Py_DECREF(tn); return -1; }
                if (ht) {
                    src_card = PySequence_GetItem(hand, 0);
                    Py_DECREF(hand);
                    if (!src_card) { Py_DECREF(trains); Py_DECREF(tn); return -1; }
                } else { Py_DECREF(hand); src_card = Py_NewRef(Py_None); }
            }
            if (src_card != Py_None) {
                PyObject *tl = PyList_New(0);
                PyObject *kind = p11_new_str("dot");
                PyObject *ctx = (tl && kind) ? PyObject_CallFunctionObjArgs(g_ctx_type, game, team, src_card, kind, Py_None, tl, NULL) : NULL;
                Py_XDECREF(tl); Py_XDECREF(kind);
                Py_DECREF(src_card);
                if (!ctx) { Py_DECREF(trains); Py_DECREF(tn); return -1; }
                PyObject *msg = NULL;
                if (acc_cstr(&msg, "  \xF0\x9F\x9A\x84 星穹列车撞击！") < 0) { Py_XDECREF(msg); Py_DECREF(ctx); Py_DECREF(trains); Py_DECREF(tn); return -1; }
                if (say_and_free(game, msg) < 0) { Py_DECREF(ctx); Py_DECREF(trains); Py_DECREF(tn); return -1; }
                PyObject *enemies = alive_enemies_impl(game, team);
                if (!enemies) { Py_DECREF(ctx); Py_DECREF(trains); Py_DECREF(tn); return -1; }
                PyObject *esnap = PySequence_List(enemies);
                Py_DECREF(enemies);
                if (!esnap) { Py_DECREF(ctx); Py_DECREF(trains); Py_DECREF(tn); return -1; }
                PyObject *edata = g(e, k_data);
                if (!edata) { Py_DECREF(esnap); Py_DECREF(ctx); Py_DECREF(trains); Py_DECREF(tn); return -1; }
                int gt1 = PyObject_RichCompareBool(edata, m_one, Py_GT);
                PyObject *mamt = gt1 > 0 ? Py_NewRef(edata) : Py_NewRef(m_one);
                if (gt1 < 0) { Py_DECREF(edata); Py_DECREF(mamt); Py_DECREF(esnap); Py_DECREF(ctx); Py_DECREF(trains); Py_DECREF(tn); return -1; }
                Py_DECREF(edata);
                Py_ssize_t en = PyList_GET_SIZE(esnap);
                for (Py_ssize_t k = 0; k < en; k++) {
                    PyObject *t = PyList_GET_ITEM(esnap, k);
                    PyObject *r = apply_packet_impl(game, ctx, t, mamt, m_zero, m_zero, 0);
                    if (!r) { Py_DECREF(mamt); Py_DECREF(esnap); Py_DECREF(ctx); Py_DECREF(trains); Py_DECREF(tn); return -1; }
                    Py_DECREF(r);
                }
                Py_DECREF(mamt); Py_DECREF(esnap); Py_DECREF(ctx);
            } else {
                Py_DECREF(src_card);
            }
        }
        Py_DECREF(trains);
    }
    {
        PyObject *te = p11_new_str("turn_end");
        if (!te) { Py_DECREF(tn); return -1; }
        int tp = p11_trigger_passives_full(game, team, te, Py_None, Py_None);
        Py_DECREF(te);
        if (tp < 0) { Py_DECREF(tn); return -1; }
    }
    /* 弃牌到上限 */
    {
        PyObject *nd = g(team, k_no_discard);
        PyObject *hl = g(team, k_hand_limit);
        PyObject *hc = p11_team_effect_sum(team, "HAND_CUT");
        if (!nd || !hl || !hc) { Py_XDECREF(nd); Py_XDECREF(hl); Py_XDECREF(hc); Py_DECREF(tn); return -1; }
        int no_disc = PyObject_IsTrue(nd);
        Py_DECREF(nd);
        if (no_disc < 0) { Py_DECREF(hl); Py_DECREF(hc); Py_DECREF(tn); return -1; }
        PyObject *lim0 = PyNumber_Subtract(hl, hc);
        Py_DECREF(hl); Py_DECREF(hc);
        if (!lim0) { Py_DECREF(tn); return -1; }
        int neg = PyObject_RichCompareBool(lim0, m_zero, Py_LT);
        if (neg < 0) { Py_DECREF(lim0); Py_DECREF(tn); return -1; }
        PyObject *limi = p11_int_obj(lim0);
        Py_DECREF(lim0);
        if (!limi) { Py_DECREF(tn); return -1; }
        long long limv = PyLong_AsLongLong(limi);
        Py_DECREF(limi);
        if (limv == -1 && PyErr_Occurred()) { Py_DECREF(tn); return -1; }
        if (neg) limv = 0;
        PyObject *hand = g(team, k_hand);
        if (!hand) { Py_DECREF(tn); return -1; }
        Py_ssize_t hn = PyObject_Length(hand);
        if (hn < 0) { Py_DECREF(hand); Py_DECREF(tn); return -1; }
        if (!no_disc && (long long)hn > limv) {
            long long excess_v = (long long)hn - limv;
            PyObject *exo = p11_new_int(excess_v);
            PyObject *is_player = g(team, k_is_player);
            if (!exo || !is_player) { Py_XDECREF(exo); Py_XDECREF(is_player); Py_DECREF(hand); Py_DECREF(tn); return -1; }
            int player = PyObject_IsTrue(is_player);
            Py_DECREF(is_player);
            if (player < 0) { Py_DECREF(exo); Py_DECREF(hand); Py_DECREF(tn); return -1; }
            PyObject *cards = NULL;
            if (player) {
                PyObject *prompt = NULL;
                if (acc_cstr(&prompt, "手牌超限，弃 ") < 0 || acc_ll(&prompt, excess_v) < 0 ||
                    acc_cstr(&prompt, " 张到牌堆底") < 0) {
                    Py_XDECREF(prompt); Py_DECREF(exo); Py_DECREF(hand); Py_DECREF(tn); return -1;
                }
                cards = p11_choose_from_hand(game, team, exo, 1, prompt);
                Py_DECREF(prompt);
            } else {
                PyObject **items = PyMem_Malloc(sizeof(PyObject *) * (size_t)(hn > 0 ? hn : 1));
                if (!items) { PyErr_NoMemory(); cards = NULL; }
                else {
                    for (Py_ssize_t i = 0; i < hn; i++) items[i] = Py_NewRef(PyList_GET_ITEM(hand, i));
                    int bad = 0;
                    for (Py_ssize_t i = 1; i < hn && !bad; i++) {
                        PyObject *cur = items[i];
                        Py_ssize_t j = i - 1;
                        while (j >= 0) {
                            int cmp = p11_key_cmp(items[j], cur);
                            if (cmp == -2) { bad = 1; break; }
                            if (cmp <= 0) break;
                            items[j + 1] = items[j];
                            j--;
                        }
                        items[j + 1] = cur;
                    }
                    if (!bad) {
                        cards = PyList_New((Py_ssize_t)excess_v);
                        if (cards) {
                            for (long long i = 0; i < excess_v; i++) {
                                PyList_SET_ITEM(cards, (Py_ssize_t)i, Py_NewRef(items[i]));
                            }
                        }
                    }
                    for (Py_ssize_t i = 0; i < hn; i++) Py_DECREF(items[i]);
                    PyMem_Free(items);
                }
            }
            Py_DECREF(exo);
            if (!cards) { Py_DECREF(hand); Py_DECREF(tn); return -1; }
            PyObject *to = p11_new_str("deck_bottom");
            int dc = to ? discard_cards_impl(game, team, cards, to) : -1;
            Py_XDECREF(to);
            if (dc < 0) { Py_DECREF(cards); Py_DECREF(hand); Py_DECREF(tn); return -1; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xF0\x9F\x97\x83 ") < 0 || p11_add(&msg, tn) < 0 ||
                acc_cstr(&msg, " 超限弃牌 ") < 0 || acc_ll(&msg, (long long)PyList_GET_SIZE(cards)) < 0 ||
                acc_cstr(&msg, " 张（牌堆底）") < 0) {
                Py_XDECREF(msg); Py_DECREF(cards); Py_DECREF(hand); Py_DECREF(tn); return -1;
            }
            if (say_and_free(game, msg) < 0) { Py_DECREF(cards); Py_DECREF(hand); Py_DECREF(tn); return -1; }
            Py_DECREF(cards);
        }
        Py_DECREF(hand);
    }
    /* 星期日 */
    {
        PyObject *effects = g(team, k_effects);
        if (!effects) { Py_DECREF(tn); return -1; }
        PyObject *sds = p11_filter_by_key(effects, "SUNDAY_READY");
        Py_DECREF(effects);
        if (!sds) { Py_DECREF(tn); return -1; }
        Py_ssize_t sn = PyList_GET_SIZE(sds);
        for (Py_ssize_t i = 0; i < sn; i++) {
            PyObject *e = PyList_GET_ITEM(sds, i);
            PyObject *effects2 = g(team, k_effects);
            if (!effects2) { Py_DECREF(sds); Py_DECREF(tn); return -1; }
            int rr = py_list_remove(effects2, e);
            Py_DECREF(effects2);
            if (rr < 0) { Py_DECREF(sds); Py_DECREF(tn); return -1; }
            if (p11_grant_extra_turn(game, team) < 0) { Py_DECREF(sds); Py_DECREF(tn); return -1; }
            PyObject *dat = g(e, k_data), *suid = g(e, k_source_uid), *stid = g(e, k_source_team);
            PyObject *kstr = p11_new_str("DMG_UP");
            PyObject *eff = (dat && suid && stid && kstr) ?
                add_effect_impl(game, team, kstr, dat, m_one, suid, stid) : NULL;
            Py_XDECREF(dat); Py_XDECREF(suid); Py_XDECREF(stid); Py_XDECREF(kstr);
            if (!eff) { Py_DECREF(sds); Py_DECREF(tn); return -1; }
            Py_DECREF(eff);
            PyObject *dat2 = g(e, k_data);
            if (!dat2) { Py_DECREF(sds); Py_DECREF(tn); return -1; }
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "  \xF0\x9F\x95\x8A 星期日效果：") < 0 || p11_add(&msg, tn) < 0 ||
                acc_cstr(&msg, " 回合结束后立即行动，增伤 ") < 0 || acc_obj(&msg, dat2) < 0 ||
                acc_cstr(&msg, "%") < 0) {
                Py_XDECREF(msg); Py_DECREF(dat2); Py_DECREF(sds); Py_DECREF(tn); return -1;
            }
            Py_DECREF(dat2);
            if (say_and_free(game, msg) < 0) { Py_DECREF(sds); Py_DECREF(tn); return -1; }
        }
        Py_DECREF(sds);
    }
    if (is_extra) {
        if (p11_team_clear_effects(team, "EXTRA_TURN_UP") < 0) { Py_DECREF(tn); return -1; }
    }
    /* 持续时间 tick */
    {
        PyObject *effects = g(team, k_effects);
        if (!effects) { Py_DECREF(tn); return -1; }
        PyObject *snap = PySequence_List(effects);
        Py_DECREF(effects);
        if (!snap) { Py_DECREF(tn); return -1; }
        Py_ssize_t en = PyList_GET_SIZE(snap);
        for (Py_ssize_t i = 0; i < en; i++) {
            PyObject *e = PyList_GET_ITEM(snap, i);
            PyObject *dur = g(e, k_duration);
            if (!dur) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
            int pos = PyObject_RichCompareBool(dur, m_zero, Py_GT);
            Py_DECREF(dur);
            if (pos < 0) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
            if (pos) {
                PyObject *od = g(e, k_duration);
                PyObject *nd = od ? PyNumber_Subtract(od, m_one) : NULL;
                Py_XDECREF(od);
                if (!nd) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
                int sr = PyObject_SetAttr(e, k_duration, nd);
                if (sr < 0) { Py_DECREF(nd); Py_DECREF(snap); Py_DECREF(tn); return -1; }
                int le = PyObject_RichCompareBool(nd, m_zero, Py_LE);
                Py_DECREF(nd);
                if (le < 0) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
                if (le) {
                    PyObject *eff2 = g(team, k_effects);
                    if (!eff2) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
                    int rr = py_list_remove(eff2, e);
                    Py_DECREF(eff2);
                    if (rr < 0) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
                }
            }
        }
        Py_DECREF(snap);
    }
    /* 护盾时限 */
    {
        PyObject *shields = g(team, k_shields);
        if (!shields) { Py_DECREF(tn); return -1; }
        PyObject *snap = PySequence_List(shields);
        Py_DECREF(shields);
        if (!snap) { Py_DECREF(tn); return -1; }
        Py_ssize_t sn = PyList_GET_SIZE(snap);
        for (Py_ssize_t i = 0; i < sn; i++) {
            PyObject *sh = PyList_GET_ITEM(snap, i);
            PyObject *tl = g(sh, k_turns_left);
            PyObject *ntl = tl ? PyNumber_Subtract(tl, m_one) : NULL;
            Py_XDECREF(tl);
            if (!ntl) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
            int sr = PyObject_SetAttr(sh, k_turns_left, ntl);
            if (sr < 0) { Py_DECREF(ntl); Py_DECREF(snap); Py_DECREF(tn); return -1; }
            int le = PyObject_RichCompareBool(ntl, m_zero, Py_LE);
            Py_DECREF(ntl);
            if (le < 0) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
            if (le) {
                PyObject *shields2 = g(team, k_shields);
                if (!shields2) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
                int rr = py_list_remove(shields2, sh);
                Py_DECREF(shields2);
                if (rr < 0) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
                PyObject *amt = g(sh, k_amount);
                if (!amt) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
                PyObject *msg = NULL;
                if (acc_cstr(&msg, "  \xF0\x9F\x9B\xA1 ") < 0 || p11_add(&msg, tn) < 0 ||
                    acc_cstr(&msg, " 的一枚护盾到期消失（") < 0 || acc_obj(&msg, amt) < 0 ||
                    acc_cstr(&msg, " 点）") < 0) {
                    Py_XDECREF(msg); Py_DECREF(amt); Py_DECREF(snap); Py_DECREF(tn); return -1;
                }
                Py_DECREF(amt);
                if (say_and_free(game, msg) < 0) { Py_DECREF(snap); Py_DECREF(tn); return -1; }
            }
        }
        Py_DECREF(snap);
    }
    /* 行动条 */
    {
        int do_reset = !is_extra;
        if (is_extra) {
            PyObject *et = g(team, k_extra_turns);
            if (!et) { Py_DECREF(tn); return -1; }
            int eq0 = PyObject_RichCompareBool(et, m_zero, Py_EQ);
            Py_DECREF(et);
            if (eq0 < 0) { Py_DECREF(tn); return -1; }
            if (eq0) do_reset = 1;
        }
        if (do_reset) {
            PyObject *av = PyObject_CallMethod(team, "action_value", NULL);
            if (!av) { Py_DECREF(tn); return -1; }
            int sr = PyObject_SetAttr(team, k_av, av);
            Py_DECREF(av);
            if (sr < 0) { Py_DECREF(tn); return -1; }
        }
    }
    {
        PyObject *hand = g(team, k_hand);
        if (!hand) { Py_DECREF(tn); return -1; }
        int htr = PyObject_IsTrue(hand);
        Py_DECREF(hand);
        if (htr < 0) { Py_DECREF(tn); return -1; }
        if (!htr) {
            int dr = p11_handle_death(game, team, Py_None, Py_None, Py_None);
            Py_DECREF(tn);
            return dr;
        }
    }
    Py_DECREF(tn);
    return 0;
}

/* _expire_av_effect(self, team, eff) */
static int
p11_expire_av_effect(PyObject *game, PyObject *team, PyObject *eff)
{
    PyObject *effects = g(team, k_effects);
    if (!effects) return -1;
    int has = list_contains_impl(effects, eff);
    if (has < 0) { Py_DECREF(effects); return -1; }
    if (!has) { Py_DECREF(effects); return 0; }
    if (py_list_remove(effects, eff) < 0) { Py_DECREF(effects); return -1; }
    Py_DECREF(effects);
    PyObject *tn = g(team, k_name);
    PyObject *ek = g(eff, k_key);
    PyObject *assets = g(game, s_assets_k);
    if (!tn || !ek || !assets) { Py_XDECREF(tn); Py_XDECREF(ek); Py_XDECREF(assets); return -1; }
    PyObject *eby = PyObject_GetAttrString(assets, "effect_by_key");
    Py_DECREF(assets);
    if (!eby) { Py_DECREF(tn); Py_DECREF(ek); return -1; }
    PyObject *meta = PyObject_GetItem(eby, ek);
    Py_DECREF(eby);
    if (!meta) { Py_DECREF(tn); Py_DECREF(ek); return -1; }
    PyObject *ename = PyDict_GetItemString(meta, "name");
    if (!ename) { Py_DECREF(meta); Py_DECREF(tn); Py_DECREF(ek); PyErr_SetString(PyExc_KeyError, "name"); return -1; }
    Py_INCREF(ename);
    Py_DECREF(meta);
    PyObject *msg = NULL;
    if (acc_cstr(&msg, "  \xE2\x8F\xB3 ") < 0 || p11_add(&msg, tn) < 0 ||
        acc_cstr(&msg, " 的「") < 0 || p11_add(&msg, ename) < 0 ||
        acc_cstr(&msg, "」结束") < 0) {
        Py_XDECREF(msg); Py_DECREF(ename); Py_DECREF(tn); Py_DECREF(ek); return -1;
    }
    Py_DECREF(ename);
    if (say_and_free(game, msg) < 0) { Py_DECREF(tn); Py_DECREF(ek); return -1; }
    if (p11_obj_eq_cstr(ek, "BURN_FULL")) {
        PyObject *suid = g(eff, k_source_uid);
        PyObject *c = suid ? p11_card_by_uid(team, suid) : NULL;
        Py_XDECREF(suid);
        if (!c) { Py_DECREF(tn); Py_DECREF(ek); return -1; }
        int alive = 0;
        if (c != Py_None) {
            if (p11_get_bool_attr(team, k_alive, &alive) < 0) { Py_DECREF(c); Py_DECREF(tn); Py_DECREF(ek); return -1; }
        }
        if (c != Py_None && alive) {
            PyObject *ce = g(c, k_energy);
            PyObject *thirty = p11_new_int(30);
            PyObject *add = (ce && thirty) ? PyNumber_Add(ce, thirty) : NULL;
            Py_XDECREF(ce); Py_XDECREF(thirty);
            if (!add) { Py_DECREF(c); Py_DECREF(tn); Py_DECREF(ek); return -1; }
            long cap = 100;
            if (energy_cap_impl(game, c, &cap) < 0) { Py_DECREF(add); Py_DECREF(c); Py_DECREF(tn); Py_DECREF(ek); return -1; }
            PyObject *capobj = PyLong_FromLong(cap);
            int lt = capobj ? PyObject_RichCompareBool(add, capobj, Py_LT) : -1;
            PyObject *res = NULL;
            if (lt > 0) { res = Py_NewRef(add); Py_DECREF(add); Py_DECREF(capobj); }
            else if (lt == 0) { res = capobj; Py_DECREF(add); }
            else { Py_DECREF(add); Py_DECREF(capobj); }
            if (!res) { Py_DECREF(c); Py_DECREF(tn); Py_DECREF(ek); return -1; }
            int sr = PyObject_SetAttr(c, k_energy, res);
            Py_DECREF(res);
            if (sr < 0) { Py_DECREF(c); Py_DECREF(tn); Py_DECREF(ek); return -1; }
            PyObject *cn = g(c, k_name);
            if (!cn) { Py_DECREF(c); Py_DECREF(tn); Py_DECREF(ek); return -1; }
            PyObject *msg2 = NULL;
            if (acc_cstr(&msg2, "  \xF0\x9F\x94\xA5 完全燃烧结束，") < 0 || p11_add(&msg2, cn) < 0 ||
                acc_cstr(&msg2, " 恢复 30% 能量") < 0) {
                Py_XDECREF(msg2); Py_DECREF(cn); Py_DECREF(c); Py_DECREF(tn); Py_DECREF(ek); return -1;
            }
            Py_DECREF(cn);
            if (say_and_free(game, msg2) < 0) { Py_DECREF(c); Py_DECREF(tn); Py_DECREF(ek); return -1; }
        }
        Py_DECREF(c);
    } else if (p11_obj_eq_cstr(ek, "LIEYANG")) {
        if (p11_team_clear_effects(team, "SPARK") < 0) { Py_DECREF(tn); Py_DECREF(ek); return -1; }
        PyObject *msg2 = NULL;
        if (acc_cstr(&msg2, "  \xF0\x9F\x8C\x85 ") < 0 || p11_add(&msg2, tn) < 0 ||
            acc_cstr(&msg2, " 的烈阳结束，火种清零") < 0) {
            Py_XDECREF(msg2); Py_DECREF(tn); Py_DECREF(ek); return -1;
        }
        if (say_and_free(game, msg2) < 0) { Py_DECREF(tn); Py_DECREF(ek); return -1; }
    }
    Py_DECREF(tn); Py_DECREF(ek);
    return 0;
}

/* _advance_time(self, delta) */
static int
p11_advance_time(PyObject *game, PyObject *delta)
{
    int le = PyObject_RichCompareBool(delta, m_zero, Py_LE);
    if (le < 0) return -1;
    if (le) return 0;
    PyObject *clock = g(game, s_av_clock);
    PyObject *nclock = clock ? PyNumber_Add(clock, delta) : NULL;
    Py_XDECREF(clock);
    if (!nclock) return -1;
    int sr = PyObject_SetAttr(game, s_av_clock, nclock);
    Py_DECREF(nclock);
    if (sr < 0) return -1;
    PyObject *teams = g(game, k_teams);
    if (!teams) return -1;
    PyObject *tseq = PySequence_Fast(teams, "teams");
    Py_DECREF(teams);
    if (!tseq) return -1;
    PyObject *duel = g(game, k_duel);
    if (!duel) { Py_DECREF(tseq); return -1; }
    int duel_on = 0;
    if (duel != Py_None) { duel_on = PyObject_IsTrue(duel); if (duel_on < 0) { Py_DECREF(duel); Py_DECREF(tseq); return -1; } }
    PyObject *da = NULL, *db = NULL;
    if (duel_on && PyDict_Check(duel)) {
        PyObject *tmp = PyDict_GetItemString(duel, "a"); if (tmp) da = Py_NewRef(tmp);
        tmp = PyDict_GetItemString(duel, "b"); if (tmp) db = Py_NewRef(tmp);
    }
    Py_DECREF(duel);
    Py_ssize_t tn = PySequence_Fast_GET_SIZE(tseq);
    int rc = 0;
    for (Py_ssize_t i = 0; i < tn && rc == 0; i++) {
        PyObject *t = PySequence_Fast_GET_ITEM(tseq, i);
        int alive = 0;
        if (p11_get_bool_attr(t, k_alive, &alive) < 0) { rc = -1; break; }
        if (!alive) continue;
        if (duel_on && da && db) {
            PyObject *tid = g(t, k_tid);
            if (!tid) { rc = -1; break; }
            int ina = PyObject_RichCompareBool(tid, da, Py_EQ);
            int inb = ina < 0 ? -1 : PyObject_RichCompareBool(tid, db, Py_EQ);
            Py_DECREF(tid);
            if (ina < 0 || inb < 0) { rc = -1; break; }
            if (!ina && !inb) continue;
        }
        PyObject *av = g(t, k_av);
        PyObject *nav = av ? PyNumber_Subtract(av, delta) : NULL;
        Py_XDECREF(av);
        if (!nav) { rc = -1; break; }
        int sr2 = PyObject_SetAttr(t, k_av, nav);
        Py_DECREF(nav);
        if (sr2 < 0) { rc = -1; break; }
        PyObject *effects = g(t, k_effects);
        if (!effects) { rc = -1; break; }
        PyObject *snap = PySequence_List(effects);
        Py_DECREF(effects);
        if (!snap) { rc = -1; break; }
        Py_ssize_t en = PyList_GET_SIZE(snap);
        for (Py_ssize_t j = 0; j < en && rc == 0; j++) {
            PyObject *e = PyList_GET_ITEM(snap, j);
            PyObject *avl = g(e, k_av_left);
            if (!avl) { rc = -1; break; }
            if (avl == Py_None) { Py_DECREF(avl); continue; }
            PyObject *navl = PyNumber_Subtract(avl, delta);
            Py_DECREF(avl);
            if (!navl) { rc = -1; break; }
            int sr3 = PyObject_SetAttr(e, k_av_left, navl);
            if (sr3 < 0) { Py_DECREF(navl); rc = -1; break; }
            int le0 = PyObject_RichCompareBool(navl, m_zero, Py_LE);
            Py_DECREF(navl);
            if (le0 < 0) { rc = -1; break; }
            if (le0) {
                if (p11_expire_av_effect(game, t, e) < 0) { rc = -1; break; }
            }
        }
        Py_DECREF(snap);
    }
    Py_XDECREF(da); Py_XDECREF(db); Py_DECREF(tseq);
    return rc;
}

/* _next_actor(self) -> (team, is_extra) */
static PyObject *
p11_next_actor(PyObject *game)
{
    PyObject *ready = g(game, k_extra_ready);
    if (!ready) return NULL;
    while (1) {
        Py_ssize_t rn = PyObject_Length(ready);
        if (rn < 0) { Py_DECREF(ready); return NULL; }
        if (rn == 0) break;
        PyObject *t = p11_pop0(ready);
        if (!t) { Py_DECREF(ready); return NULL; }
        int alive = 0;
        if (p11_get_bool_attr(t, k_alive, &alive) < 0) { Py_DECREF(t); Py_DECREF(ready); return NULL; }
        if (alive) {
            PyObject *et = g(t, k_extra_turns);
            if (!et) { Py_DECREF(t); Py_DECREF(ready); return NULL; }
            int gt = PyObject_RichCompareBool(et, m_zero, Py_GT);
            if (gt < 0) { Py_DECREF(et); Py_DECREF(t); Py_DECREF(ready); return NULL; }
            if (gt) {
                PyObject *net = PyNumber_Subtract(et, m_one);
                Py_DECREF(et);
                if (!net) { Py_DECREF(t); Py_DECREF(ready); return NULL; }
                int sr = PyObject_SetAttr(t, k_extra_turns, net);
                Py_DECREF(net);
                if (sr < 0) { Py_DECREF(t); Py_DECREF(ready); return NULL; }
                Py_DECREF(ready);
                PyObject *res = PyTuple_Pack(2, t, Py_True);
                Py_DECREF(t);
                return res;
            }
            Py_DECREF(et);
        }
        Py_DECREF(t);
    }
    Py_DECREF(ready);
    PyObject *teams = g(game, k_teams);
    if (!teams) return NULL;
    PyObject *tseq = PySequence_Fast(teams, "teams");
    Py_DECREF(teams);
    if (!tseq) return NULL;
    Py_ssize_t tn = PySequence_Fast_GET_SIZE(tseq);
    PyObject *duel = g(game, k_duel);
    if (!duel) { Py_DECREF(tseq); return NULL; }
    int duel_on = 0;
    if (duel != Py_None) { duel_on = PyObject_IsTrue(duel); if (duel_on < 0) { Py_DECREF(duel); Py_DECREF(tseq); return NULL; } }
    PyObject *da = NULL, *db = NULL;
    if (duel_on && PyDict_Check(duel)) {
        PyObject *tmp = PyDict_GetItemString(duel, "a"); if (tmp) da = Py_NewRef(tmp);
        tmp = PyDict_GetItemString(duel, "b"); if (tmp) db = Py_NewRef(tmp);
    }
    Py_DECREF(duel);
    PyObject *cands = PyList_New(0);
    if (!cands) { Py_XDECREF(da); Py_XDECREF(db); Py_DECREF(tseq); return NULL; }
    for (Py_ssize_t i = 0; i < tn; i++) {
        PyObject *t = PySequence_Fast_GET_ITEM(tseq, i);
        int alive = 0;
        if (p11_get_bool_attr(t, k_alive, &alive) < 0) goto na_fail;
        if (!alive) continue;
        if (duel_on && da && db) {
            PyObject *tid = g(t, k_tid);
            if (!tid) goto na_fail;
            int ina = PyObject_RichCompareBool(tid, da, Py_EQ);
            int inb = ina < 0 ? -1 : PyObject_RichCompareBool(tid, db, Py_EQ);
            Py_DECREF(tid);
            if (ina < 0 || inb < 0) goto na_fail;
            if (!ina && !inb) continue;
        }
        if (PyList_Append(cands, t) < 0) goto na_fail;
    }
    Py_XDECREF(da); Py_XDECREF(db); Py_DECREF(tseq);
    if (PyList_GET_SIZE(cands) == 0) {
        PyObject *teams2 = g(game, k_teams);
        if (!teams2) { Py_DECREF(cands); return NULL; }
        PyObject *t0 = PySequence_GetItem(teams2, 0);
        Py_DECREF(teams2);
        Py_DECREF(cands);
        if (!t0) return NULL;
        PyObject *res = PyTuple_Pack(2, t0, Py_False);
        Py_DECREF(t0);
        return res;
    }
    /* delta = min(t.av for t in cands) */
    PyObject *delta = NULL;
    {
        Py_ssize_t cn = PyList_GET_SIZE(cands);
        for (Py_ssize_t i = 0; i < cn; i++) {
            PyObject *t = PyList_GET_ITEM(cands, i);
            PyObject *av = g(t, k_av);
            if (!av) { Py_XDECREF(delta); Py_DECREF(cands); return NULL; }
            if (!delta) delta = av;
            else {
                int lt = PyObject_RichCompareBool(av, delta, Py_LT);
                if (lt < 0) { Py_DECREF(av); Py_DECREF(delta); Py_DECREF(cands); return NULL; }
                if (lt) { Py_DECREF(delta); delta = av; }
                else Py_DECREF(av);
            }
        }
    }
    {
        int gt = PyObject_RichCompareBool(delta, m_zero, Py_GT);
        if (gt < 0) { Py_DECREF(delta); Py_DECREF(cands); return NULL; }
        if (gt) {
            if (p11_advance_time(game, delta) < 0) { Py_DECREF(delta); Py_DECREF(cands); return NULL; }
        }
        Py_DECREF(delta);
    }
    /* 稳定排序：key=(round(av,6), -speed(), tid) */
    {
        PyObject *bi = PyEval_GetBuiltins();
        PyObject *rfn = PyDict_GetItemString(bi, "round");
        PyObject *sixo = PyLong_FromLong(6);
        Py_ssize_t cn = PyList_GET_SIZE(cands);
        PyObject **items = PyMem_Malloc(sizeof(PyObject *) * (size_t)(cn > 0 ? cn : 1));
        PyObject **keys = PyMem_Malloc(sizeof(PyObject *) * (size_t)(cn > 0 ? cn : 1));
        if (!items || !keys || !sixo || !rfn) {
            PyMem_Free(items); PyMem_Free(keys); Py_XDECREF(sixo); Py_DECREF(cands);
            if (!rfn || !sixo) PyErr_SetString(PyExc_RuntimeError, "round unavailable");
            return NULL;
        }
        for (Py_ssize_t i = 0; i < cn; i++) {
            PyObject *t = PyList_GET_ITEM(cands, i);
            items[i] = Py_NewRef(t);
            PyObject *av = g(t, k_av);
            PyObject *rnd = av ? PyObject_CallFunctionObjArgs(rfn, av, sixo, NULL) : NULL;
            Py_XDECREF(av);
            PyObject *sp = PyObject_CallMethod(t, "speed", NULL);
            PyObject *nsp = sp ? PyNumber_Negative(sp) : NULL;
            Py_XDECREF(sp);
            PyObject *tid = g(t, k_tid);
            keys[i] = (rnd && nsp && tid) ? PyTuple_Pack(3, rnd, nsp, tid) : NULL;
            Py_XDECREF(rnd); Py_XDECREF(nsp); Py_XDECREF(tid);
            if (!keys[i]) {
                for (Py_ssize_t j = 0; j <= i; j++) { if (keys[j]) Py_DECREF(keys[j]); Py_DECREF(items[j]); }
                PyMem_Free(items); PyMem_Free(keys); Py_DECREF(sixo); Py_DECREF(cands);
                return NULL;
            }
        }
        for (Py_ssize_t i = 1; i < cn; i++) {
            PyObject *cur = items[i], *curk = keys[i];
            Py_ssize_t j = i - 1;
            while (j >= 0) {
                int gt = PyObject_RichCompareBool(keys[j], curk, Py_GT);
                if (gt < 0) {
                    for (Py_ssize_t q = 0; q < cn; q++) { Py_DECREF(keys[q]); Py_DECREF(items[q]); }
                    PyMem_Free(items); PyMem_Free(keys); Py_DECREF(sixo); Py_DECREF(cands);
                    return NULL;
                }
                if (!gt) break;
                items[j + 1] = items[j];
                keys[j + 1] = keys[j];
                j--;
            }
            items[j + 1] = cur;
            keys[j + 1] = curk;
        }
        PyObject *first = Py_NewRef(items[0]);
        for (Py_ssize_t i = 0; i < cn; i++) { Py_DECREF(items[i]); Py_DECREF(keys[i]); }
        PyMem_Free(items); PyMem_Free(keys); Py_DECREF(sixo);
        Py_DECREF(cands);
        PyObject *res = PyTuple_Pack(2, first, Py_False);
        Py_DECREF(first);
        return res;
    }
na_fail:
    Py_XDECREF(da); Py_XDECREF(db); Py_DECREF(cands); Py_DECREF(tseq);
    return NULL;
}

static PyObject *
p11_import_player_turn(PyObject *game)
{
    PyObject *mod = PyObject_GetAttrString((PyObject *)Py_TYPE(game), "__module__");
    char buf[300];
    strcpy(buf, "engine.cli");
    if (mod && PyUnicode_Check(mod)) {
        const char *mu = PyUnicode_AsUTF8(mod);
        const char *dot = mu ? strrchr(mu, '.') : NULL;
        if (dot) {
            size_t plen = (size_t)(dot - mu);
            if (plen > 230) plen = 230;
            memcpy(buf, mu, plen);
            buf[plen] = 0;
            strcat(buf, ".cli");
        }
    }
    Py_XDECREF(mod);
    PyObject *cli = PyImport_ImportModule(buf);
    if (!cli) return NULL;
    PyObject *pt = PyObject_GetAttrString(cli, "player_turn");
    Py_DECREF(cli);
    return pt;
}

static int
p11_call_hook(PyObject *fn, PyObject *game, PyObject *team)
{
    PyObject *r = PyObject_CallFunctionObjArgs(fn, game, team, NULL);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

/* _after_turn(self, team, is_extra) */
static int
p11_after_turn(PyObject *game, PyObject *team, int is_extra)
{
    int alive = 0;
    if (p11_get_bool_attr(team, k_alive, &alive) < 0) return -1;
    if (alive) return p11_end_turn(game, team, is_extra);
    return 0;
}



/* take_turn(self, team, is_extra=False) */
static int
p11_take_turn(PyObject *game, PyObject *team, int is_extra)
{
    if (PyObject_SetAttr(game, k_current_team, team) < 0) return -1;
    {
        PyObject *teams = g(game, k_teams);
        PyObject *human = g(game, k_human_tids);
        if (!teams || !human) { Py_XDECREF(teams); Py_XDECREF(human); return -1; }
        PyObject *tseq = PySequence_Fast(teams, "teams");
        Py_DECREF(teams);
        if (!tseq) { Py_DECREF(human); return -1; }
        PyObject *tid = g(team, k_tid);
        if (!tid) { Py_DECREF(tseq); Py_DECREF(human); return -1; }
        int in_h = PySequence_Contains(human, tid);
        Py_DECREF(tid); Py_DECREF(human);
        if (in_h < 0) { Py_DECREF(tseq); return -1; }
        Py_ssize_t tn = PySequence_Fast_GET_SIZE(tseq);
        for (Py_ssize_t i = 0; i < tn; i++) {
            PyObject *t = PySequence_Fast_GET_ITEM(tseq, i);
            PyObject *val = (t == team && in_h) ? Py_True : Py_False;
            if (PyObject_SetAttr(t, k_is_player, val) < 0) { Py_DECREF(tseq); return -1; }
        }
        Py_DECREF(tseq);
    }
    /* TURN_SKIP */
    {
        int has_skip = p11_team_has_effect(team, "TURN_SKIP");
        if (has_skip < 0) return -1;
        if (has_skip) {
            if (p11_team_clear_effects(team, "TURN_SKIP") < 0) return -1;
            PyObject *tn = g(team, k_name);
            if (!tn) return -1;
            PyObject *msg = NULL;
            if (acc_cstr(&msg, "\n\xE2\x8F\xAD ") < 0 || p11_add(&msg, tn) < 0 ||
                acc_cstr(&msg, " 的回合被跳过！") < 0) {
                Py_XDECREF(msg); Py_DECREF(tn); return -1;
            }
            Py_DECREF(tn);
            if (say_and_free(game, msg) < 0) return -1;
            return p11_after_turn(game, team, is_extra);
        }
    }
    if (p11_inc_attr(team, k_turn_index) < 0) return -1;
    PyObject *prev_damage = g(team, k_turn_damage);
    if (!prev_damage) return -1;
    if (PyObject_SetAttr(team, k_turn_damage, m_zero) < 0 ||
        PyObject_SetAttr(team, k_turn_skills, m_zero) < 0 ||
        PyObject_SetAttr(team, k_turn_basics, m_zero) < 0) { Py_DECREF(prev_damage); return -1; }
    {
        PyObject *nl = PyList_New(0);
        if (!nl) { Py_DECREF(prev_damage); return -1; }
        int sr = PyObject_SetAttr(team, k_stolen_this_turn, nl);
        Py_DECREF(nl);
        if (sr < 0) { Py_DECREF(prev_damage); return -1; }
    }
    {
        PyObject *hand = g(team, k_hand);
        if (!hand) { Py_DECREF(prev_damage); return -1; }
        PyObject *snap = PySequence_List(hand);
        Py_DECREF(hand);
        if (!snap) { Py_DECREF(prev_damage); return -1; }
        Py_ssize_t hn = PyList_GET_SIZE(snap);
        for (Py_ssize_t i = 0; i < hn; i++) {
            PyObject *c = PyList_GET_ITEM(snap, i);
            if (PyObject_SetAttr(c, k_basic_used, m_zero) < 0 ||
                PyObject_SetAttr(c, k_skill_used, m_zero) < 0 ||
                PyObject_SetAttr(c, k_action_count, m_zero) < 0) { Py_DECREF(snap); Py_DECREF(prev_damage); return -1; }
            PyObject *cd = g(c, k_cooldowns);
            if (!cd) { Py_DECREF(snap); Py_DECREF(prev_damage); return -1; }
            if (PyDict_Check(cd)) {
                PyObject *keys = PyDict_Keys(cd);
                if (!keys) { Py_DECREF(cd); Py_DECREF(snap); Py_DECREF(prev_damage); return -1; }
                Py_ssize_t kn = PyList_GET_SIZE(keys);
                for (Py_ssize_t k = 0; k < kn; k++) {
                    PyObject *key = PyList_GET_ITEM(keys, k);
                    PyObject *val = PyDict_GetItemWithError(cd, key);
                    if (!val) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_KeyError, "cd"); Py_DECREF(keys); Py_DECREF(cd); Py_DECREF(snap); Py_DECREF(prev_damage); return -1; }
                    Py_INCREF(val);
                    PyObject *sub = PyNumber_Subtract(val, m_one);
                    Py_DECREF(val);
                    if (!sub) { Py_DECREF(keys); Py_DECREF(cd); Py_DECREF(snap); Py_DECREF(prev_damage); return -1; }
                    int gt = PyObject_RichCompareBool(sub, m_zero, Py_GT);
                    PyObject *nv = gt > 0 ? sub : Py_NewRef(m_zero);
                    if (gt > 0) ; else Py_DECREF(sub);
                    if (gt < 0 || !nv) { Py_XDECREF(nv); Py_DECREF(keys); Py_DECREF(cd); Py_DECREF(snap); Py_DECREF(prev_damage); return -1; }
                    int s2 = PyDict_SetItem(cd, key, nv);
                    Py_DECREF(nv);
                    if (s2 < 0) { Py_DECREF(keys); Py_DECREF(cd); Py_DECREF(snap); Py_DECREF(prev_damage); return -1; }
                }
                Py_DECREF(keys);
            }
            Py_DECREF(cd);
        }
        Py_DECREF(snap);
    }
    {
        PyObject *tn = g(team, k_name);
        if (!tn) { Py_DECREF(prev_damage); return -1; }
        PyObject *msg = NULL;
        if (is_extra) {
            if (acc_cstr(&msg, "\n───── ") < 0 || p11_add(&msg, tn) < 0 ||
                acc_cstr(&msg, " 的额外回合 ─────") < 0) {
                Py_XDECREF(msg); Py_DECREF(tn); Py_DECREF(prev_damage); return -1;
            }
        } else {
            PyObject *speed = PyObject_CallMethod(team, "speed", NULL);
            PyObject *av = g(team, k_av);
            PyObject *sp = g(team, k_sp);
            if (!speed || !av || !sp) {
                Py_XDECREF(speed); Py_XDECREF(av); Py_XDECREF(sp); Py_DECREF(tn); Py_DECREF(prev_damage); return -1;
            }
            if (acc_cstr(&msg, "\n═════ ") < 0 || p11_add(&msg, tn) < 0 ||
                acc_cstr(&msg, " 的回合（速度 ") < 0 || acc_obj(&msg, speed) < 0 ||
                acc_cstr(&msg, "，行动值 ") < 0 || p11_acc_fmt(&msg, av, ".1f") < 0 ||
                acc_cstr(&msg, "，战绩点 ") < 0 || acc_obj(&msg, sp) < 0 ||
                acc_cstr(&msg, "）═════") < 0) {
                Py_XDECREF(msg); Py_DECREF(speed); Py_DECREF(av); Py_DECREF(sp); Py_DECREF(tn); Py_DECREF(prev_damage); return -1;
            }
            Py_DECREF(speed); Py_DECREF(av); Py_DECREF(sp);
        }
        Py_DECREF(tn);
        if (say_and_free(game, msg) < 0) { Py_DECREF(prev_damage); return -1; }
    }
    {
        PyObject *r = PyObject_CallMethod(game, "_trigger_other_turn_start", "O", team);
        if (!r) { Py_DECREF(prev_damage); return -1; }
        Py_DECREF(r);
        r = PyObject_CallMethod(game, "_tick_turn_start_effects", "O", team);
        if (!r) { Py_DECREF(prev_damage); return -1; }
        Py_DECREF(r);
    }
    {
        int alive = 0, go = 0;
        if (p11_get_bool_attr(team, k_alive, &alive) < 0 || p11_get_bool_attr(game, s_game_over, &go) < 0) { Py_DECREF(prev_damage); return -1; }
        if (!alive || go) {
    Py_DECREF(prev_damage);
            return p11_after_turn(game, team, is_extra);
        }
    }
    {
        PyObject *ie = PyDict_New();
        PyObject *kstr = p11_new_str("TURN_DAMAGE");
        PyObject *trig = p11_new_str("turn_start");
        if (!ie || !kstr || !trig) { Py_XDECREF(ie); Py_XDECREF(kstr); Py_XDECREF(trig); Py_DECREF(prev_damage); return -1; }
        PyDict_SetItem(ie, kstr, prev_damage);
        int tp = p11_trigger_passives_full(game, team, trig, Py_None, ie);
        Py_DECREF(ie); Py_DECREF(kstr); Py_DECREF(trig);
        if (tp < 0) { Py_DECREF(prev_damage); return -1; }
    }
    Py_DECREF(prev_damage);
    {
        PyObject *r = PyObject_CallMethod(game, "_auto_skills", "O", team);
        if (!r) return -1;
        Py_DECREF(r);
    }
    {
        int go = 0, alive = 0;
        if (p11_get_bool_attr(game, s_game_over, &go) < 0 || p11_get_bool_attr(team, k_alive, &alive) < 0) return -1;
        if (!go && alive) {
            PyObject *tid = g(team, k_tid);
            PyObject *hooks = g(game, k_turn_hooks);
            if (!tid || !hooks) { Py_XDECREF(tid); Py_XDECREF(hooks); return -1; }
            int in_h = PyDict_Check(hooks) ? PyDict_Contains(hooks, tid) : 0;
            if (in_h < 0) { Py_DECREF(tid); Py_DECREF(hooks); return -1; }
            if (in_h) {
                PyObject *fn = PyObject_GetItem(hooks, tid);
                Py_DECREF(tid); Py_DECREF(hooks);
                if (!fn) return -1;
                int rc = p11_call_hook(fn, game, team);
                Py_DECREF(fn);
                return rc;
            }
            Py_DECREF(hooks);
            PyObject *ht = g(game, k_human_tids);
            PyObject *ctrls = g(game, k_controllers);
            if (!ht || !ctrls) { Py_XDECREF(ht); Py_XDECREF(ctrls); Py_DECREF(tid); return -1; }
            int is_h = PySequence_Contains(ht, tid);
            Py_DECREF(ht);
            if (is_h < 0) { Py_DECREF(ctrls); Py_DECREF(tid); return -1; }
            if (is_h) {
                Py_DECREF(ctrls); Py_DECREF(tid);
                PyObject *pt = p11_import_player_turn(game);
                if (!pt) return -1;
                int rc = p11_call_hook(pt, game, team);
                Py_DECREF(pt);
                if (rc < 0) return -1;
            } else {
                int in_c = PyDict_Check(ctrls) ? PyDict_Contains(ctrls, tid) : 0;
                if (in_c < 0) { Py_DECREF(ctrls); Py_DECREF(tid); return -1; }
                if (in_c) {
                    PyObject *fn = PyObject_GetItem(ctrls, tid);
                    Py_DECREF(ctrls); Py_DECREF(tid);
                    if (!fn) return -1;
                    int rc = p11_call_hook(fn, game, team);
                    Py_DECREF(fn);
                    if (rc < 0) return -1;
                } else { Py_DECREF(ctrls); Py_DECREF(tid); }
            }
        }
    }
    {
        int go = 0;
        if (p11_get_bool_attr(game, s_game_over, &go) < 0) return -1;
        if (go) return 0;
    }
    return p11_after_turn(game, team, is_extra);
}

/* play(self, max_turns=2000) -> winner */
static PyObject *
p11_play(PyObject *game, PyObject *max_turns_obj)
{
    long long max_turns = 2000;
    if (max_turns_obj && max_turns_obj != Py_None) {
        if (obj_to_ll(max_turns_obj, &max_turns) < 0) return NULL;
    }
    long long turns = 0;
    PyObject *go = NULL;
    /* 每轮重新读取 game_over（可能被外部修改） */
    while (1) {
        Py_XDECREF(go);
        go = g(game, s_game_over);
        if (!go) return NULL;
        int over = PyObject_IsTrue(go);
        if (over < 0) { Py_DECREF(go); return NULL; }
        if (over || turns >= max_turns) break;
        PyObject *pair = p11_next_actor(game);
        if (!pair) { Py_DECREF(go); return NULL; }
        PyObject *team = PyTuple_GET_ITEM(pair, 0);
        int is_extra = PyObject_IsTrue(PyTuple_GET_ITEM(pair, 1));
        if (is_extra < 0) { Py_DECREF(pair); Py_DECREF(go); return NULL; }
        int alive = 0;
        if (p11_get_bool_attr(team, k_alive, &alive) < 0) { Py_DECREF(pair); Py_DECREF(go); return NULL; }
        if (!alive) { Py_DECREF(pair); continue; }
        turns += 1;
        int rc = p11_take_turn(game, team, is_extra);
        Py_DECREF(pair);
        if (rc < 0) { Py_DECREF(go); return NULL; }
    }
    Py_XDECREF(go);
    {
        PyObject *go2 = g(game, s_game_over);
        if (!go2) return NULL;
        int over = PyObject_IsTrue(go2);
        Py_DECREF(go2);
        if (over < 0) return NULL;
        if (!over) {
            PyObject *ui = g(game, s_ui);
            if (!ui) return NULL;
            PyObject *say = PyObject_GetAttrString(ui, "say");
            Py_DECREF(ui);
            PyObject *msg = p11_new_str("达到最大回合数，平局。");
            if (!say || !msg) { Py_XDECREF(say); Py_XDECREF(msg); return NULL; }
            PyObject *r = PyObject_CallFunctionObjArgs(say, msg, NULL);
            Py_DECREF(say); Py_DECREF(msg);
            if (!r) return NULL;
            Py_DECREF(r);
        }
    }
    return g(game, k_winner);
}


/* =====================================================================
 * 第十一部分方法包装（fastcall）
 * ===================================================================== */
#define P11_BIND(n, ...) \
    PyObject *slots[n] = {NULL}; unsigned char filled[n] = {0}; \
    static const char *names[n] = {__VA_ARGS__}; \
    if (bind_args(kwnames, args, nargs, names, slots, filled, n) < 0) return NULL;
#define P11_REQ(i, fn) do { if (!filled[i]) { PyErr_SetString(PyExc_TypeError, fn "() missing args"); return NULL; } } while (0)

static PyObject *gm_say(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "text"); P11_REQ(0, "say");
    PyObject *log = g(game, k_log);
    if (!log) return NULL;
    PyObject *r = PyObject_CallMethod(log, "append", "O", slots[0]);
    Py_DECREF(log);
    if (!r) return NULL;
    Py_DECREF(r);
    PyObject *ui = g(game, s_ui);
    if (!ui) return NULL;
    r = PyObject_CallMethod(ui, "say", "O", slots[0]);
    Py_DECREF(ui);
    if (!r) return NULL;
    Py_DECREF(r);
    Py_RETURN_NONE;
}

static PyObject *gm_team_label(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "t"); P11_REQ(0, "team_label");
    return p11_team_label(slots[0]);
}

static PyObject *gm__card_has_passive(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "card", "trigger"); P11_REQ(0, "_card_has_passive"); P11_REQ(1, "_card_has_passive");
    int r = card_has_passive_trigger(game, slots[0], slots[1]);
    if (r < 0) return NULL;
    if (r) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static PyObject *gm__req_ok(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "sd"); P11_REQ(0, "_req_ok"); P11_REQ(1, "_req_ok");
    int r = p11_req_ok(slots[0], slots[1]);
    if (r < 0) return NULL;
    if (r) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static PyObject *gm__card_by_uid(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "uid"); P11_REQ(0, "_card_by_uid"); P11_REQ(1, "_card_by_uid");
    return p11_card_by_uid(slots[0], slots[1]);
}

static PyObject *gm__choose_from_hand(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(4, "team", "count", "visible", "prompt"); P11_REQ(0, "_choose_from_hand"); P11_REQ(1, "_choose_from_hand");
    P11_REQ(2, "_choose_from_hand"); P11_REQ(3, "_choose_from_hand");
    int vis = PyObject_IsTrue(slots[2]);
    if (vis < 0) return NULL;
    return p11_choose_from_hand(game, slots[0], slots[1], vis, slots[3]);
}

static PyObject *gm_choose_enemy_targets(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "needs"); P11_REQ(0, "choose_enemy_targets"); P11_REQ(1, "choose_enemy_targets");
    return p11_choose_targets(game, slots[0], slots[1], 0);
}

static PyObject *gm_choose_any_targets(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "needs"); P11_REQ(0, "choose_any_targets"); P11_REQ(1, "choose_any_targets");
    return p11_choose_targets(game, slots[0], slots[1], 1);
}

static PyObject *gm__alloc_total(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(4, "alloc", "team", "card", "args"); P11_REQ(0, "_alloc_total"); P11_REQ(1, "_alloc_total"); P11_REQ(2, "_alloc_total"); P11_REQ(3, "_alloc_total");
    return p11_alloc_total(slots[0], slots[1], slots[2], slots[3]);
}

static PyObject *gm__resolve_args(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(5, "team", "card", "sd", "targets", "args");
    P11_REQ(0, "_resolve_args"); P11_REQ(1, "_resolve_args"); P11_REQ(2, "_resolve_args"); P11_REQ(3, "_resolve_args"); P11_REQ(4, "_resolve_args");
    return p11_resolve_args(game, slots[0], slots[1], slots[2], slots[3], slots[4]);
}

static PyObject *gm__consume_effect(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "consume"); P11_REQ(0, "_consume_effect"); P11_REQ(1, "_consume_effect");
    if (p11_consume_effect(slots[0], slots[1]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm_gain_strange_energy(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "gain_strange_energy");
    if (p11_gain_strange_energy(slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__use_strange_energy(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "use"); P11_REQ(0, "_use_strange_energy"); P11_REQ(1, "_use_strange_energy");
    return p11_use_strange_energy(game, slots[0], slots[1]);
}

static PyObject *gm__gamble_times(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "src"); P11_REQ(0, "_gamble_times");
    return p11_gamble_times(game, slots[0]);
}

static PyObject *gm_deck_weight(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "key"); P11_REQ(0, "deck_weight");
    return p11_deck_weight(game, slots[0]);
}

static PyObject *gm__gain_energy(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(3, "team", "card", "amount"); P11_REQ(0, "_gain_energy"); P11_REQ(1, "_gain_energy"); P11_REQ(2, "_gain_energy");
    if (p11_gain_energy(game, slots[0], slots[1], slots[2]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm_current_round(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    return p11_current_round(game);
}

static PyObject *gm__handle_death(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(4, "tgt", "killer_team", "killer_card", "removed_cards"); P11_REQ(0, "_handle_death");
    PyObject *kt = filled[1] ? slots[1] : Py_None;
    PyObject *kc = filled[2] ? slots[2] : Py_None;
    PyObject *rc = filled[3] ? slots[3] : Py_None;
    if (p11_handle_death(game, slots[0], kt, kc, rc) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__gilgamesh_on_death(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "dead", "removed_cards"); P11_REQ(0, "_gilgamesh_on_death");
    PyObject *rc = filled[1] ? slots[1] : Py_None;
    if (p11_gilgamesh_on_death(game, slots[0], rc) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__try_bailu_revive(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "dead"); P11_REQ(0, "_try_bailu_revive");
    int r = p11_try_bailu_revive(game, slots[0]);
    if (r < 0) return NULL;
    if (r) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static PyObject *gm__check_game_over(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    if (p11_check_game_over(game) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__mutate_hand(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "tgt", "count"); P11_REQ(0, "_mutate_hand"); P11_REQ(1, "_mutate_hand");
    if (p11_mutate_hand(game, slots[0], slots[1]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm_grant_extra_turn(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "grant_extra_turn");
    if (p11_grant_extra_turn(game, slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__save_turn_state(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "_save_turn_state");
    return p11_save_turn_state(slots[0]);
}

static PyObject *gm__restore_turn_state(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "st"); P11_REQ(0, "_restore_turn_state"); P11_REQ(1, "_restore_turn_state");
    if (p11_restore_turn_state(slots[0], slots[1]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__begin_nested_extra_turn(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "_begin_nested_extra_turn");
    if (p11_nested_begin(game, slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__end_nested_extra_turn(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "_end_nested_extra_turn");
    if (p11_nested_end(game, slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__run_nested_extra_turn(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "_run_nested_extra_turn");
    if (p11_nested_run(game, slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm_finish_nested_extra_turn(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "finish_nested_extra_turn");
    if (p11_finish_nested(game, slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__form_tier(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "_form_tier");
    return p11_form_tier(slots[0]);
}

static PyObject *gm__tick_turn_start_effects(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "_tick_turn_start_effects");
    if (p11_tick_turn_start_effects(game, slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__auto_skills(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "team"); P11_REQ(0, "_auto_skills");
    if (p11_auto_skills(game, slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm_clear_effects_on(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(4, "team", "mode", "eid", "ctx"); P11_REQ(0, "clear_effects_on"); P11_REQ(1, "clear_effects_on"); P11_REQ(2, "clear_effects_on");
    PyObject *ctx = filled[3] ? slots[3] : Py_None;
    return p11_clear_effects_on(game, slots[0], slots[1], slots[2], ctx);
}

static PyObject *gm_do_basic(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(4, "team", "card", "targets", "use_energy"); P11_REQ(0, "do_basic"); P11_REQ(1, "do_basic");
    PyObject *targets = filled[2] ? slots[2] : Py_None;
    PyObject *ue = filled[3] ? slots[3] : m_zero;
    return p11_do_basic(game, slots[0], slots[1], targets, ue);
}

static PyObject *gm_do_skill(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(7, "team", "card", "skill_name", "targets", "args", "use_energy", "recast");
    P11_REQ(0, "do_skill"); P11_REQ(1, "do_skill");
    PyObject *sn = filled[2] ? slots[2] : NULL;
    PyObject *sn_own = NULL;
    if (!sn) { sn_own = p11_new_str("skill"); sn = sn_own; if (!sn) return NULL; }
    PyObject *targets = filled[3] ? slots[3] : Py_None;
    PyObject *targs = filled[4] ? slots[4] : Py_None;
    PyObject *ue = filled[5] ? slots[5] : m_zero;
    int recast = 0;
    if (filled[6]) { recast = PyObject_IsTrue(slots[6]); if (recast < 0) { Py_XDECREF(sn_own); return NULL; } }
    PyObject *r = p11_do_skill(game, slots[0], slots[1], sn, targets, targs, ue, recast);
    Py_XDECREF(sn_own);
    return r;
}

static PyObject *gm_do_ult(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(5, "team", "card", "targets", "args", "use_energy"); P11_REQ(0, "do_ult"); P11_REQ(1, "do_ult");
    PyObject *targets = filled[2] ? slots[2] : Py_None;
    PyObject *targs = filled[3] ? slots[3] : Py_None;
    PyObject *ue = filled[4] ? slots[4] : m_zero;
    return p11_do_ult(game, slots[0], slots[1], targets, targs, ue);
}

static PyObject *gm_end_turn(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "is_extra"); P11_REQ(0, "end_turn");
    int ie = 0;
    if (filled[1]) { ie = PyObject_IsTrue(slots[1]); if (ie < 0) return NULL; }
    if (p11_end_turn(game, slots[0], ie) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__advance_time(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "delta"); P11_REQ(0, "_advance_time");
    if (p11_advance_time(game, slots[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__expire_av_effect(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "eff"); P11_REQ(0, "_expire_av_effect"); P11_REQ(1, "_expire_av_effect");
    if (p11_expire_av_effect(game, slots[0], slots[1]) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__next_actor(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    return p11_next_actor(game);
}

static PyObject *gm_play(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(1, "max_turns");
    PyObject *mt = filled[0] ? slots[0] : Py_None;
    return p11_play(game, mt);
}

static PyObject *gm_take_turn(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "is_extra"); P11_REQ(0, "take_turn");
    int ie = 0;
    if (filled[1]) { ie = PyObject_IsTrue(slots[1]); if (ie < 0) return NULL; }
    if (p11_take_turn(game, slots[0], ie) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *gm__after_turn(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(2, "team", "is_extra"); P11_REQ(0, "_after_turn");
    int ie = 0;
    if (filled[1]) { ie = PyObject_IsTrue(slots[1]); if (ie < 0) return NULL; }
    if (p11_after_turn(game, slots[0], ie) < 0) return NULL;
    Py_RETURN_NONE;
}

/* =====================================================================
 * 第十二部分：run_instant / status_lines / _scale_digits 的 C 实现
 * ===================================================================== */

static PyObject *
ri_fmt(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    PyObject *parts = PyList_New(0);
    if (!parts) { va_end(ap); return NULL; }
    const char *p = fmt, *start = fmt;
    int ok = 1;
    while (*p && ok) {
        if (*p != '%') { p++; continue; }
        if (p > start) {
            PyObject *lit = PyUnicode_DecodeUTF8(start, p - start, "strict");
            if (!lit || PyList_Append(parts, lit) < 0) { Py_XDECREF(lit); ok = 0; break; }
            Py_DECREF(lit);
        }
        p++;
        char spec = *p++;
        if (spec == '%') {
            PyObject *lit = PyUnicode_FromString("%");
            if (!lit || PyList_Append(parts, lit) < 0) { Py_XDECREF(lit); ok = 0; break; }
            Py_DECREF(lit);
        } else if (spec == 'S') {
            PyObject *o = va_arg(ap, PyObject *);
            PyObject *v = PyObject_Str(o);
            if (!v || PyList_Append(parts, v) < 0) { Py_XDECREF(v); ok = 0; break; }
            Py_DECREF(v);
        } else if (spec == 'U') {
            PyObject *o = va_arg(ap, PyObject *);
            if (PyList_Append(parts, o) < 0) { ok = 0; break; }
        } else if (spec == 's') {
            const char *cs = va_arg(ap, const char *);
            PyObject *v = PyUnicode_FromString(cs ? cs : "");
            if (!v || PyList_Append(parts, v) < 0) { Py_XDECREF(v); ok = 0; break; }
            Py_DECREF(v);
        } else if (spec == 'z' && *p == 'd') {
            p++;
            Py_ssize_t v = va_arg(ap, Py_ssize_t);
            PyObject *vo = PyUnicode_FromFormat("%zd", v);
            if (!vo || PyList_Append(parts, vo) < 0) { Py_XDECREF(vo); ok = 0; break; }
            Py_DECREF(vo);
        } else if (spec == 'l' && *p == 'd') {
            p++;
            long v = va_arg(ap, long);
            PyObject *vo = PyUnicode_FromFormat("%ld", v);
            if (!vo || PyList_Append(parts, vo) < 0) { Py_XDECREF(vo); ok = 0; break; }
            Py_DECREF(vo);
        } else {
            PyErr_Format(PyExc_ValueError, "ri_fmt: bad specifier %%%c", spec);
            ok = 0;
            break;
        }
        start = p;
    }
    if (ok && p > start) {
        PyObject *lit = PyUnicode_DecodeUTF8(start, p - start, "strict");
        if (!lit || PyList_Append(parts, lit) < 0) { Py_XDECREF(lit); ok = 0; }
        else Py_DECREF(lit);
    }
    va_end(ap);
    if (!ok) { Py_DECREF(parts); return NULL; }
    PyObject *empty = PyUnicode_FromString("");
    if (!empty) { Py_DECREF(parts); return NULL; }
    PyObject *res = PyUnicode_Join(empty, parts);
    Py_DECREF(empty);
    Py_DECREF(parts);
    return res;
}

static PyObject *ri_shield_cls = NULL;
static PyObject *ri_models_mod = NULL;
static PyObject *ri_u_ult = NULL, *ri_u_skill = NULL;
static PyObject *ri_zero_obj = NULL, *ri_one_obj = NULL;

static PyObject *
ri_make_shield(PyObject *amount, PyObject *uid)
{
    if (!ri_shield_cls) {
        if (!ri_models_mod) {
            ri_models_mod = PyImport_ImportModule("engine.models");
            if (!ri_models_mod) return NULL;
        }
        ri_shield_cls = PyObject_GetAttrString(ri_models_mod, "Shield");
        if (!ri_shield_cls) return NULL;
    }
    return PyObject_CallFunctionObjArgs(ri_shield_cls, amount, uid, NULL);
}

static PyObject *
ri_make_ctx(PyObject *game, PyObject *src, PyObject *caster, PyObject *kind, PyObject *target)
{
    PyObject *tl = NULL;
    if (target) {
        tl = PyList_New(1);
        if (!tl) return NULL;
        PyList_SET_ITEM(tl, 0, Py_NewRef(target));
    }
    PyObject *r = PyObject_CallFunctionObjArgs(g_ctx_type, game, src, caster, kind,
                                               Py_None, tl ? tl : Py_None, NULL);
    Py_XDECREF(tl);
    return r;
}

static PyObject *ri_kind(const char *s)
{
    if (strcmp(s, "ult") == 0) {
        if (!ri_u_ult) ri_u_ult = PyUnicode_InternFromString("ult");
        return ri_u_ult;
    }
    if (!ri_u_skill) ri_u_skill = PyUnicode_InternFromString("skill");
    return ri_u_skill;
}

static int
ri_apply_ll(PyObject *game, PyObject *ctx, PyObject *tgt, long long m, long long n, long long k, int pierce)
{
    PyObject *mo = PyLong_FromLongLong(m);
    PyObject *no = PyLong_FromLongLong(n);
    PyObject *ko = PyLong_FromLongLong(k);
    if (!mo || !no || !ko) { Py_XDECREF(mo); Py_XDECREF(no); Py_XDECREF(ko); return -1; }
    PyObject *r = apply_packet_impl(game, ctx, tgt, mo, no, ko, pierce);
    Py_DECREF(mo); Py_DECREF(no); Py_DECREF(ko);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

static int
ri_say_msg(PyObject *game, PyObject *msg)
{
    if (!msg) return -1;
    return say_and_free(game, msg);
}

static PyObject *
ri_ask_ui(PyObject *game, PyObject *labels, const char *prompt)
{
    PyObject *ui = PyObject_GetAttrString(game, "ui");
    if (!ui) return NULL;
    PyObject *ask = PyObject_GetAttrString(ui, "ask");
    Py_DECREF(ui);
    if (!ask) return NULL;
    PyObject *args = PyTuple_Pack(1, labels);
    PyObject *kw = PyDict_New();
    PyObject *ps = PyUnicode_FromString(prompt);
    if (!args || !kw || !ps) { Py_XDECREF(args); Py_XDECREF(kw); Py_XDECREF(ps); Py_DECREF(ask); return NULL; }
    PyDict_SetItemString(kw, "prompt", ps);
    Py_DECREF(ps);
    PyObject *r = PyObject_Call(ask, args, kw);
    Py_DECREF(ask); Py_DECREF(args); Py_DECREF(kw);
    return r;
}

static PyObject *
ri_call1(PyObject *obj, const char *name, PyObject *a)
{
    PyObject *m = PyObject_GetAttrString(obj, name);
    if (!m) return NULL;
    PyObject *r = PyObject_CallFunctionObjArgs(m, a, NULL);
    Py_DECREF(m);
    return r;
}

static PyObject *
ri_call2(PyObject *obj, const char *name, PyObject *a, PyObject *b)
{
    PyObject *m = PyObject_GetAttrString(obj, name);
    if (!m) return NULL;
    PyObject *r = PyObject_CallFunctionObjArgs(m, a, b, NULL);
    Py_DECREF(m);
    return r;
}

/* self.on_team_gain_cards(tgt, list) 等返回 None 的调用 */
static int
ri_call2_void(PyObject *obj, const char *name, PyObject *a, PyObject *b)
{
    PyObject *r = ri_call2(obj, name, a, b);
    if (!r) return -1;
    Py_DECREF(r);
    return 0;
}

static int
ri_energy_up(PyObject *game, PyObject *card, PyObject *add_obj)
{
    long cap = 0;
    if (energy_cap_impl(game, card, &cap) < 0) return -1;
    PyObject *cap_obj = PyLong_FromLong(cap);
    PyObject *en = PyObject_GetAttrString(card, "energy");
    if (!cap_obj || !en) { Py_XDECREF(cap_obj); Py_XDECREF(en); return -1; }
    PyObject *s = PyNumber_Add(en, add_obj);
    Py_DECREF(en);
    if (!s) { Py_DECREF(cap_obj); return -1; }
    int lt = PyObject_RichCompareBool(s, cap_obj, Py_LT);
    if (lt < 0) { Py_DECREF(s); Py_DECREF(cap_obj); return -1; }
    PyObject *val = lt ? s : Py_NewRef(cap_obj);
    if (lt) { /* s 已持有 */ } else { Py_DECREF(s); }
    int rc = PyObject_SetAttrString(card, "energy", val);
    Py_DECREF(val); Py_DECREF(cap_obj);
    return rc;
}

static int
ri_effect_sum_ll(PyObject *team, const char *key, long long *out)
{
    PyObject *v = p11_team_effect_sum(team, key);
    if (!v) return -1;
    int rc = obj_to_ll(v, out);
    Py_DECREF(v);
    return rc;
}

static int
ri_clear_team_effect(PyObject *team, const char *key)
{
    return p11_team_clear_effects(team, key);
}

static int
ri_team_alive(PyObject *t, int *out)
{
    PyObject *a = PyObject_GetAttrString(t, "alive");
    if (!a) return -1;
    int r = PyObject_IsTrue(a);
    Py_DECREF(a);
    if (r < 0) return -1;
    *out = r;
    return 0;
}

/* ---- _scale_digits ---- */
static PyObject *
gm_scale_digits(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    if (kwnames || nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "_scale_digits expects 4 positional args");
        return NULL;
    }
    long long m, n, k, new_total;
    if (obj_to_ll(args[0], &m) < 0 || obj_to_ll(args[1], &n) < 0 ||
        obj_to_ll(args[2], &k) < 0 || obj_to_ll(args[3], &new_total) < 0)
        return NULL;
    long long total = m + n + k;
    if (total <= 0)
        return Py_BuildValue("(LLL)", 0LL, new_total, 0LL);
    if (new_total == total)
        return Py_BuildValue("(LLL)", m, n, k);
    double ratio = (double)new_total / (double)total;
    long long src[3] = {m, n, k};
    long long vals[3];
    for (int i = 0; i < 3; i++)
        vals[i] = (long long)floor((double)src[i] * ratio);
    long long rem = new_total - (vals[0] + vals[1] + vals[2]);
    int order[3], on = 0;
    for (int i = 0; i < 3; i++) if (src[i] > 0) order[on++] = i;
    if (on == 0) { order[0] = 0; on = 1; }
    int i = 0;
    while (rem > 0) { vals[order[i % on]] += 1; rem -= 1; i++; }
    while (rem < 0) {
        for (int j = 0; j < on && rem < 0; j++) {
            int jj = order[j];
            if (vals[jj] > 0) { vals[jj] -= 1; rem += 1; }
        }
    }
    return Py_BuildValue("(LLL)", vals[0], vals[1], vals[2]);
}

static PyObject *
fc_scale_digits(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *a, *b, *c, *d;
    if (!PyArg_ParseTuple(args, "OOOO", &a, &b, &c, &d)) return NULL;
    PyObject *arr[4] = {a, b, c, d};
    return gm_scale_digits(NULL, arr, 4, NULL);
}

/* ---- status_lines ---- */
static PyObject *
gm_status_lines(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    if (kwnames || nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "status_lines expects 1 arg");
        return NULL;
    }
    PyObject *team = args[0];
    PyObject *lines = PyList_New(0);
    PyObject *effs = PyList_New(0);
    if (!lines || !effs) { Py_XDECREF(lines); Py_XDECREF(effs); return NULL; }
    PyObject *effects = PyObject_GetAttrString(team, "effects");
    PyObject *assets_obj = PyObject_GetAttrString(game, "assets");
    PyObject *assets = assets_obj ? PyObject_GetAttrString(assets_obj, "effect_by_key") : NULL;
    Py_XDECREF(assets_obj);
    if (!effects || !assets) { Py_XDECREF(effects); Py_XDECREF(assets); Py_DECREF(lines); Py_DECREF(effs); return NULL; }

    Py_ssize_t ne = PyList_Check(effects) ? PyList_GET_SIZE(effects) : 0;
    for (Py_ssize_t idx = 0; idx < ne; idx++) {
        PyObject *e = PyList_GET_ITEM(effects, idx);
        PyObject *key = PyObject_GetAttrString(e, "key");
        if (!key) goto fail;
        PyObject *meta = PyObject_GetItem(assets, key);
        Py_DECREF(key);
        if (!meta) goto fail;
        PyObject *mname = PyDict_GetItemString(meta, "name");
        if (!mname) { Py_DECREF(meta); PyErr_SetString(PyExc_KeyError, "name"); goto fail; }
        Py_INCREF(mname);
        Py_DECREF(meta);
        PyObject *data = PyObject_GetAttrString(e, "data");
        PyObject *av = PyObject_GetAttrString(e, "av_left");
        PyObject *dur = PyObject_GetAttrString(e, "duration");
        if (!data || !av || !dur) { Py_XDECREF(data); Py_XDECREF(av); Py_XDECREF(dur); Py_DECREF(mname); goto fail; }
        PyObject *msg = NULL, *tmp = NULL;
        if (av != Py_None) {
            PyObject *spec = PyUnicode_FromString(".0f");
            PyObject *fv = PyObject_Format(av, spec);
            Py_DECREF(spec);
            if (!fv) { Py_DECREF(data); Py_DECREF(av); Py_DECREF(dur); Py_DECREF(mname); goto fail; }
            msg = ri_fmt("(%S行动值)", fv);
            Py_DECREF(fv);
        } else {
            long long dv = 0;
            if (obj_to_ll(dur, &dv) < 0) { Py_DECREF(data); Py_DECREF(av); Py_DECREF(dur); Py_DECREF(mname); goto fail; }
            if (dv == 0) msg = PyUnicode_FromString("(永久)");
            else if (dv > 0) { PyObject *do_ = PyLong_FromLongLong(dv); msg = ri_fmt("(%S回合)", do_); Py_XDECREF(do_); }
            else msg = PyUnicode_FromString("");
        }
        if (!msg) { Py_DECREF(data); Py_DECREF(av); Py_DECREF(dur); Py_DECREF(mname); goto fail; }
        PyObject *piece = ri_fmt("%S%S%U", mname, data, msg);
        Py_DECREF(msg); Py_DECREF(data); Py_DECREF(av); Py_DECREF(dur); Py_DECREF(mname);
        if (!piece) goto fail;
        if (PyList_Append(effs, piece) < 0) { Py_DECREF(piece); goto fail; }
        Py_DECREF(piece);
    }
    Py_DECREF(effects); Py_DECREF(assets);
    effects = NULL; assets = NULL;

    /* 第一行 */
    PyObject *name = PyObject_GetAttrString(team, "name");
    PyObject *hand = PyObject_GetAttrString(team, "hand");
    PyObject *hlim = PyObject_GetAttrString(team, "hand_limit");
    if (!name || !hand || !hlim) { Py_XDECREF(name); Py_XDECREF(hand); Py_XDECREF(hlim); goto fail; }
    long sh = 0;
    if (team_shield_total_impl(team, &sh) < 0) { Py_DECREF(name); Py_DECREF(hand); Py_DECREF(hlim); goto fail; }
    PyObject *sm = PyObject_GetAttrString(team, "speed");
    if (!sm) { Py_DECREF(name); Py_DECREF(hand); Py_DECREF(hlim); goto fail; }
    PyObject *speed = PyObject_CallNoArgs(sm);
    Py_DECREF(sm);
    if (!speed) { Py_DECREF(name); Py_DECREF(hand); Py_DECREF(hlim); goto fail; }
    PyObject *av = PyObject_GetAttrString(team, "av");
    PyObject *se = PyObject_GetAttrString(team, "strange_energy");
    PyObject *gk = PyObject_GetAttrString(team, "gamble_k");
    PyObject *alive = PyObject_GetAttrString(team, "alive");
    if (!av || !se || !gk || !alive) {
        Py_XDECREF(av); Py_XDECREF(se); Py_XDECREF(gk); Py_XDECREF(alive);
        Py_DECREF(name); Py_DECREF(hand); Py_DECREF(hlim); Py_DECREF(speed); goto fail;
    }
    Py_ssize_t hn = PyObject_Length(hand);
    PyObject *msg = NULL;
    if (acc_cstr(&msg, "  ") < 0 || acc_obj(&msg, name) < 0 || acc_cstr(&msg, ": 手牌") < 0 ||
        acc_ll(&msg, (long long)hn) < 0 || acc_cstr(&msg, "/") < 0 || acc_obj(&msg, hlim) < 0)
        goto linefail;
    if (sh) {
        if (acc_cstr(&msg, " 护盾") < 0 || acc_ll(&msg, sh) < 0) goto linefail;
    }
    if (acc_cstr(&msg, " 速度") < 0 || acc_obj(&msg, speed) < 0 || acc_cstr(&msg, " 行动值") < 0) goto linefail;
    {
        PyObject *sp = PyUnicode_FromString(".1f");
        PyObject *fv = PyObject_Format(av, sp);
        Py_DECREF(sp);
        if (!fv) goto linefail;
        if (acc_add(&msg, fv) < 0) goto linefail;
    }
    if (acc_cstr(&msg, " 奇异能量") < 0 || acc_obj(&msg, se) < 0 || acc_cstr(&msg, "(k=") < 0) goto linefail;
    {
        PyObject *sp = PyUnicode_FromString(".2f");
        PyObject *fv = PyObject_Format(gk, sp);
        Py_DECREF(sp);
        if (!fv) goto linefail;
        if (acc_add(&msg, fv) < 0) goto linefail;
    }
    if (acc_cstr(&msg, ")") < 0) goto linefail;
    {
        int al = PyObject_IsTrue(alive);
        if (al < 0) goto linefail;
        if (!al && acc_cstr(&msg, " [阵亡]") < 0) goto linefail;
    }
    if (PyList_Append(lines, msg) < 0) goto linefail;
    Py_CLEAR(msg);

    if (PyList_GET_SIZE(effs) > 0) {
        PyObject *sep = PyUnicode_FromString(" | ");
        if (!sep) goto linefail;
        PyObject *joined = PyUnicode_Join(sep, effs);
        Py_DECREF(sep);
        if (!joined) goto linefail;
        PyObject *l2 = ri_fmt("    效果: %U", joined);
        Py_DECREF(joined);
        if (!l2) goto linefail;
        if (PyList_Append(lines, l2) < 0) { Py_DECREF(l2); goto linefail; }
        Py_DECREF(l2);
    }
    Py_DECREF(name); Py_DECREF(hand); Py_DECREF(hlim); Py_DECREF(speed);
    Py_DECREF(av); Py_DECREF(se); Py_DECREF(gk); Py_DECREF(alive);
    Py_DECREF(effs);
    return lines;

linefail:
    Py_XDECREF(msg);
    Py_DECREF(name); Py_DECREF(hand); Py_DECREF(hlim); Py_DECREF(speed);
    Py_XDECREF(av); Py_XDECREF(se); Py_XDECREF(gk); Py_XDECREF(alive);
    goto fail;
fail:
    Py_XDECREF(effects); Py_XDECREF(assets);
    Py_DECREF(lines); Py_DECREF(effs);
    return NULL;
}

/* ---- run_instant 分支实现 ---- */
static int
ri_b_shield(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)key; (void)duration;
    int alive = 0;
    if (ri_team_alive(tgt, &alive) < 0) return -1;
    if (!alive) return 0;
    PyObject *amount = PyNumber_Long(data);
    PyObject *uid = PyObject_GetAttrString(caster, "uid");
    PyObject *shields = PyObject_GetAttrString(tgt, "shields");
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    PyObject *sh = (amount && uid) ? ri_make_shield(amount, uid) : NULL;
    int rc = -1;
    if (sh && shields && name) {
        if (PyList_Append(shields, sh) < 0) goto done;
        PyObject *msg = ri_fmt("  🛡 %S 获得 %S 护盾", name, data);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
    }
done:
    Py_XDECREF(amount); Py_XDECREF(uid); Py_XDECREF(shields); Py_XDECREF(name); Py_XDECREF(sh);
    return rc;
}

static int
ri_b_shield_topup(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)key; (void)duration;
    long cur = 0;
    long long dv = 0;
    if (team_shield_total_impl(tgt, &cur) < 0) return -1;
    if (obj_to_ll(data, &dv) < 0) return -1;
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    PyObject *uid = PyObject_GetAttrString(caster, "uid");
    PyObject *shields = PyObject_GetAttrString(tgt, "shields");
    int rc = -1;
    if (!name || !uid || !shields) goto done;
    if (cur < dv) {
        PyObject *amt = PyLong_FromLongLong(dv - cur);
        PyObject *sh = amt ? ri_make_shield(amt, uid) : NULL;
        Py_XDECREF(amt);
        if (!sh) goto done;
        if (PyList_Append(shields, sh) < 0) { Py_DECREF(sh); goto done; }
        Py_DECREF(sh);
        PyObject *diff = PyLong_FromLongLong(dv - cur);
        if (!diff) goto done;
        PyObject *msg = ri_fmt("  🛡 %S 护盾补足至 %S（+%S）", name, data, diff);
        Py_DECREF(diff);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
    } else {
        PyObject *msg = ri_fmt("  🛡 %S 当前护盾 %ld ≥ %S，补足无效", name, cur, data);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
    }
done:
    Py_XDECREF(name); Py_XDECREF(uid); Py_XDECREF(shields);
    return rc;
}

static int
ri_b_consume_shield(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)caster; (void)key; (void)data; (void)duration;
    long total = 0;
    if (team_shield_total_impl(tgt, &total) < 0) return -1;
    PyObject *shields = PyObject_GetAttrString(tgt, "shields");
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    int rc = -1;
    if (!shields || !name) goto done;
    PyObject *clr = PyObject_CallMethod(shields, "clear", NULL);
    if (!clr) goto done;
    Py_DECREF(clr);
    PyObject *msg = ri_fmt("  🛡 %S 消耗了 %ld 点护盾", name, total);
    if (!msg) goto done;
    rc = ri_say_msg(game, msg);
done:
    Py_XDECREF(shields); Py_XDECREF(name);
    return rc;
}

static int
ri_b_kill(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)key; (void)data; (void)duration;
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    if (!name) return -1;
    PyObject *msg = ri_fmt("  ☠ %S 被即死！", name);
    Py_DECREF(name);
    if (ri_say_msg(game, msg) < 0) return -1;
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    if (!hand) return -1;
    PyObject *removed = PySequence_List(hand);
    Py_DECREF(hand);
    if (!removed) return -1;
    int rc = p11_handle_death(game, tgt, src, caster, removed);
    Py_DECREF(removed);
    return rc;
}

static int
ri_b_purge_self(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)key; (void)data; (void)duration;
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    if (!hand) return -1;
    PyObject *cards = PySequence_List(hand);
    Py_DECREF(hand);
    if (!cards) return -1;
    Py_ssize_t n = PyList_GET_SIZE(cards);
    for (Py_ssize_t i = n - 1; i >= 0; i--) {
        if (PyList_GET_ITEM(cards, i) == caster) {
            if (PySequence_DelItem(cards, i) < 0) { Py_DECREF(cards); return -1; }
        }
    }
    Py_ssize_t cnt = PyList_GET_SIZE(cards);
    int rc = discard_cards_impl(game, tgt, cards, s2_discard);
    if (rc < 0) { Py_DECREF(cards); return rc; }
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    PyObject *cname = PyObject_GetAttrString(caster, "name");
    if (!name || !cname) { Py_XDECREF(name); Py_XDECREF(cname); Py_DECREF(cards); return -1; }
    PyObject *msg = ri_fmt("  🗑 %S 弃掉除 %S 外的 %zd 张手牌", name, cname, cnt);
    Py_DECREF(name); Py_DECREF(cname); Py_DECREF(cards);
    if (!msg) return -1;
    return ri_say_msg(game, msg);
}

static int
ri_b_reclaim(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)caster; (void)key; (void)duration;
    long long dv = 0;
    if (obj_to_ll(data, &dv) < 0) return -1;
    PyObject *discard = PyObject_GetAttrString(game, "discard_pile");
    PyObject *got = PyList_New(0);
    PyObject *rng = PyObject_GetAttrString(game, "rng");
    if (!discard || !got || !rng) { Py_XDECREF(discard); Py_XDECREF(got); Py_XDECREF(rng); return -1; }
    Py_ssize_t dn = PyList_GET_SIZE(discard);
    long long times = dv < (long long)dn ? dv : (long long)dn;
    int rc = -1;
    for (long long i = 0; i < times; i++) {
        PyObject *c = ri_call1(rng, "choice", discard);
        if (!c) goto done;
        PyObject *rm = ri_call1(discard, "remove", c);
        if (!rm) { Py_DECREF(c); goto done; }
        Py_DECREF(rm);
        if (PyList_Append(got, c) < 0) { Py_DECREF(c); goto done; }
        Py_DECREF(c);
    }
    if (PyList_GET_SIZE(got) > 0) {
        PyObject *hand = PyObject_GetAttrString(tgt, "hand");
        PyObject *name = PyObject_GetAttrString(tgt, "name");
        if (!hand || !name) { Py_XDECREF(hand); Py_XDECREF(name); goto done; }
        PyObject *ext = ri_call1(hand, "extend", got);
        if (!ext) { Py_DECREF(hand); Py_DECREF(name); goto done; }
        Py_DECREF(ext);
        PyObject *cnt = PyLong_FromSsize_t(PyList_GET_SIZE(got));
        PyObject *msg = cnt ? ri_fmt("  ♻ %S 从弃牌堆回收 %S 张", name, cnt) : NULL;
        Py_XDECREF(cnt);
        if (!msg) { Py_DECREF(hand); Py_DECREF(name); goto done; }
        int sr = ri_say_msg(game, msg);
        if (sr < 0) { Py_DECREF(hand); Py_DECREF(name); goto done; }
        if (ri_call2_void(game, "on_team_gain_cards", tgt, got) < 0) { Py_DECREF(hand); Py_DECREF(name); goto done; }
        Py_DECREF(hand); Py_DECREF(name);
    }
    rc = 0;
done:
    Py_XDECREF(discard); Py_XDECREF(got); Py_XDECREF(rng);
    return rc;
}

static int
ri_b_energy_up(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)tgt; (void)key; (void)duration;
    return ri_energy_up(game, caster, data);
}

static int
ri_b_bs_draw5(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)caster; (void)key; (void)data; (void)duration;
    PyObject *discard = PyObject_GetAttrString(game, "discard_pile");
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    PyObject *five = PyLong_FromLong(5);
    if (!discard || !hand || !name || !five) {
        Py_XDECREF(discard); Py_XDECREF(hand); Py_XDECREF(name); Py_XDECREF(five);
        return -1;
    }
    int rc = -1;
    for (int guard = 0; guard < 500; guard++) {
        PyObject *er = PyObject_CallMethod(game, "_ensure_deck", NULL);
        if (!er) goto done;
        Py_DECREF(er);
        PyObject *deck = PyObject_GetAttrString(game, "deck");
        if (!deck) goto done;
        if (!PyList_Check(deck) || PyList_GET_SIZE(deck) == 0) { Py_DECREF(deck); break; }
        PyObject *c = PyObject_CallMethod(deck, "pop", NULL);
        Py_DECREF(deck);
        if (!c) goto done;
        PyObject *stars = PyObject_GetAttrString(c, "stars");
        PyObject *cname = PyObject_GetAttrString(c, "name");
        if (!stars || !cname) { Py_XDECREF(stars); Py_XDECREF(cname); Py_DECREF(c); goto done; }
        int ge = PyObject_RichCompareBool(stars, five, Py_GE);
        if (ge < 0) { Py_DECREF(stars); Py_DECREF(cname); Py_DECREF(c); goto done; }
        if (ge) {
            if (PyList_Append(hand, c) < 0) { Py_DECREF(stars); Py_DECREF(cname); Py_DECREF(c); goto done; }
            PyObject *one = PyList_New(1);
            if (!one) { Py_DECREF(stars); Py_DECREF(cname); Py_DECREF(c); goto done; }
            PyList_SET_ITEM(one, 0, Py_NewRef(c));
            int gr = ri_call2_void(game, "on_team_gain_cards", tgt, one);
            Py_DECREF(one);
            if (gr < 0) { Py_DECREF(stars); Py_DECREF(cname); Py_DECREF(c); goto done; }
            PyObject *msg = ri_fmt("  🦢 %S 占卜：摸到五星 %S，保留", name, cname);
            Py_DECREF(stars); Py_DECREF(cname); Py_DECREF(c);
            if (!msg) goto done;
            if (ri_say_msg(game, msg) < 0) goto done;
            break;
        } else {
            if (PyList_Append(discard, c) < 0) { Py_DECREF(stars); Py_DECREF(cname); Py_DECREF(c); goto done; }
            PyObject *msg = ri_fmt("  🦢 %S 占卜：摸到 %S（%S★），弃掉重摸", name, cname, stars);
            Py_DECREF(stars); Py_DECREF(cname); Py_DECREF(c);
            if (!msg) goto done;
            if (ri_say_msg(game, msg) < 0) goto done;
        }
    }
    rc = 0;
done:
    Py_XDECREF(discard); Py_XDECREF(hand); Py_XDECREF(name); Py_XDECREF(five);
    return rc;
}

static int
ri_b_mutate(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)src; (void)caster; (void)duration;
    PyObject *assets = PyObject_GetAttrString(game, "assets");
    if (!assets) return -1;
    PyObject *meta = ri_call1(assets, "effect_meta_by_key", key);
    Py_DECREF(assets);
    if (!meta) return -1;
    int hit = 0;
    if (hit_check_impl(game, ctx, tgt, meta, &hit) < 0) { Py_DECREF(meta); return -1; }
    Py_DECREF(meta);
    PyObject *zero = PyLong_FromLong(0);
    PyObject *one = PyLong_FromLong(1);
    if (!zero || !one) { Py_XDECREF(zero); Py_XDECREF(one); return -1; }
    int rc = -1;
    if (!hit) {
        if (PyObject_SetAttrString(ctx, "last_hit", zero) < 0) goto done;
        PyObject *mem = PyObject_GetAttrString(ctx, "mem");
        PyObject *idx = g_inputs_dict ? PyDict_GetItemString(g_inputs_dict, "LAST_HIT") : NULL;
        if (!mem || !idx) { Py_XDECREF(mem); goto done; }
        int sr = PyObject_SetItem(mem, idx, zero);
        Py_DECREF(mem);
        if (sr < 0) goto done;
        PyObject *name = PyObject_GetAttrString(tgt, "name");
        if (!name) goto done;
        PyObject *msg = ri_fmt("  ✗ 手牌改造未命中（%S）", name);
        Py_DECREF(name);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
        goto done;
    }
    if (PyObject_SetAttrString(ctx, "last_hit", one) < 0) goto done;
    {
        PyObject *cnt = PyNumber_Long(data);
        if (!cnt) goto done;
        rc = p11_mutate_hand(game, tgt, cnt);
        Py_DECREF(cnt);
    }
done:
    Py_DECREF(zero); Py_DECREF(one);
    return rc;
}

static PyObject *
ri_call0(PyObject *obj, const char *name)
{
    PyObject *m = PyObject_GetAttrString(obj, name);
    if (!m) return NULL;
    PyObject *r = PyObject_CallNoArgs(m);
    Py_DECREF(m);
    return r;
}

static int
ri_b_reveal(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)caster; (void)key; (void)duration;
    PyObject *isp = PyObject_GetAttrString(src, "is_player");
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    if (!isp || !hand || !name) { Py_XDECREF(isp); Py_XDECREF(hand); Py_XDECREF(name); return -1; }
    int isp_t = PyObject_IsTrue(isp);
    Py_DECREF(isp);
    if (isp_t < 0) { Py_DECREF(hand); Py_DECREF(name); return -1; }
    if (!isp_t) { Py_DECREF(hand); Py_DECREF(name); return 0; }
    Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    if (hn == 0) {
        PyObject *msg = ri_fmt("  👁 %S 没有手牌", name);
        Py_DECREF(hand); Py_DECREF(name);
        if (!msg) return -1;
        return ri_say_msg(game, msg);
    }
    long long dv = 0;
    if (obj_to_ll(data, &dv) < 0) { Py_DECREF(hand); Py_DECREF(name); return -1; }
    Py_ssize_t n = dv < (long long)hn ? (Py_ssize_t)dv : hn;
    PyObject *rng = PyObject_GetAttrString(game, "rng");
    PyObject *kobj = PyLong_FromSsize_t(n);
    PyObject *sample = (rng && kobj) ? ri_call2(rng, "sample", hand, kobj) : NULL;
    Py_XDECREF(rng); Py_XDECREF(kobj); Py_DECREF(hand);
    if (!sample) { Py_DECREF(name); return -1; }
    PyObject *labels = PyList_New(0);
    if (!labels) { Py_DECREF(sample); Py_DECREF(name); return -1; }
    Py_ssize_t sn = PyList_GET_SIZE(sample);
    int rc = -1;
    for (Py_ssize_t i = 0; i < sn; i++) {
        PyObject *c = PyList_GET_ITEM(sample, i);
        PyObject *b = ri_call0(c, "brief");
        if (!b) goto done;
        int ap = PyList_Append(labels, b);
        Py_DECREF(b);
        if (ap < 0) goto done;
    }
    {
        PyObject *joined = PyUnicode_Join(s2_comma_space, labels);
        if (!joined) goto done;
        PyObject *msg = ri_fmt("  👁 %S 手牌展示：%U", name, joined);
        Py_DECREF(joined);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
    }
done:
    Py_DECREF(labels); Py_DECREF(sample); Py_DECREF(name);
    return rc;
}

static int
ri_b_fugue_out(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)caster; (void)key; (void)duration;
    long long dv = 0;
    if (obj_to_ll(data, &dv) < 0) return -1;
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    PyObject *limbo = PyObject_GetAttrString(tgt, "limbo_return");
    PyObject *rng = PyObject_GetAttrString(game, "rng");
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    if (!hand || !limbo || !rng || !name) {
        Py_XDECREF(hand); Py_XDECREF(limbo); Py_XDECREF(rng); Py_XDECREF(name); return -1;
    }
    Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    Py_ssize_t n = dv < (long long)hn ? (Py_ssize_t)dv : hn;
    int rc = -1;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *c = ri_call1(rng, "choice", hand);
        if (!c) goto done;
        PyObject *rm = ri_call1(hand, "remove", c);
        if (!rm) { Py_DECREF(c); goto done; }
        Py_DECREF(rm);
        int ap = PyList_Append(limbo, c);
        Py_DECREF(c);
        if (ap < 0) goto done;
    }
    if (n > 0) {
        PyObject *nobj = PyLong_FromSsize_t(n);
        if (!nobj) goto done;
        int lr = ri_call2_void(game, "on_team_lose_cards", tgt, nobj);
        if (lr < 0) { Py_DECREF(nobj); goto done; }
        PyObject *msg = ri_fmt("  🌫 %S 的 %S 张手牌被暂时移出（到其回合结束时归还）", name, nobj);
        Py_DECREF(nobj);
        if (!msg) goto done;
        if (ri_say_msg(game, msg) < 0) goto done;
    }
    rc = 0;
done:
    Py_XDECREF(hand); Py_XDECREF(limbo); Py_XDECREF(rng); Py_XDECREF(name);
    return rc;
}

static PyObject *
ri_five_star_pool(PyObject *hand)
{
    PyObject *pool = PyList_New(0);
    PyObject *five = PyLong_FromLong(5);
    if (!pool || !five) { Py_XDECREF(pool); Py_XDECREF(five); return NULL; }
    Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PyList_GET_ITEM(hand, i);
        PyObject *stars = PyObject_GetAttrString(c, "stars");
        if (!stars) { Py_DECREF(pool); Py_DECREF(five); return NULL; }
        int ge = PyObject_RichCompareBool(stars, five, Py_GE);
        Py_DECREF(stars);
        if (ge < 0) { Py_DECREF(pool); Py_DECREF(five); return NULL; }
        if (ge && PyList_Append(pool, c) < 0) { Py_DECREF(pool); Py_DECREF(five); return NULL; }
    }
    Py_DECREF(five);
    return pool;
}

static PyObject *
ri_labels_for_pool(PyObject *pool)
{
    PyObject *labels = PyList_New(0);
    if (!labels) return NULL;
    Py_ssize_t n = PyList_GET_SIZE(pool);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *b = ri_call0(PyList_GET_ITEM(pool, i), "brief");
        if (!b) { Py_DECREF(labels); return NULL; }
        int ap = PyList_Append(labels, b);
        Py_DECREF(b);
        if (ap < 0) { Py_DECREF(labels); return NULL; }
    }
    return labels;
}

static int
ri_b_topaz_steal5(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)caster; (void)key; (void)data; (void)duration;
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    if (!hand || !name) { Py_XDECREF(hand); Py_XDECREF(name); return -1; }
    PyObject *pool = ri_five_star_pool(hand);
    if (!pool) { Py_DECREF(hand); Py_DECREF(name); return -1; }
    if (PyList_GET_SIZE(pool) == 0) {
        PyObject *msg = ri_fmt("  %S 没有五星角色可交", name);
        Py_DECREF(pool); Py_DECREF(hand); Py_DECREF(name);
        if (!msg) return -1;
        return ri_say_msg(game, msg);
    }
    int rc = -1;
    PyObject *pick = NULL, *labels = NULL, *idx = NULL, *isp = NULL;
    PyObject *sname = PyObject_GetAttrString(src, "name");
    PyObject *pname = NULL;
    if (!sname) goto done;
    isp = PyObject_GetAttrString(tgt, "is_player");
    if (!isp) goto done;
    int ipt = PyObject_IsTrue(isp);
    if (ipt < 0) goto done;
    if (ipt) {
        labels = ri_labels_for_pool(pool);
        if (!labels) goto done;
        idx = ri_ask_ui(game, labels, "选择一张五星角色交给对方");
        if (!idx) goto done;
        Py_ssize_t ii = 0;
        if (idx != Py_None) {
            ii = PyNumber_AsSsize_t(idx, PyExc_IndexError);
            if (ii == -1 && PyErr_Occurred()) goto done;
        }
        if (ii < 0 || ii >= PyList_GET_SIZE(pool)) { PyErr_SetString(PyExc_IndexError, "pool index"); goto done; }
        pick = Py_NewRef(PyList_GET_ITEM(pool, ii));
    } else {
        PyObject *rng = PyObject_GetAttrString(game, "rng");
        if (!rng) goto done;
        pick = ri_call1(rng, "choice", pool);
        Py_DECREF(rng);
        if (!pick) goto done;
    }
    {
        PyObject *rm = ri_call1(hand, "remove", pick);
        if (!rm) goto done;
        Py_DECREF(rm);
        PyObject *one = PyLong_FromLong(1);
        if (!one) goto done;
        int lr = ri_call2_void(game, "on_team_lose_cards", tgt, one);
        Py_DECREF(one);
        if (lr < 0) goto done;
        PyObject *shand = PyObject_GetAttrString(src, "hand");
        if (!shand) goto done;
        int ap = PyList_Append(shand, pick);
        Py_DECREF(shand);
        if (ap < 0) goto done;
        PyObject *one_list = PyList_New(1);
        if (!one_list) goto done;
        PyList_SET_ITEM(one_list, 0, Py_NewRef(pick));
        int gr = ri_call2_void(game, "on_team_gain_cards", src, one_list);
        Py_DECREF(one_list);
        if (gr < 0) goto done;
        pname = PyObject_GetAttrString(pick, "name");
        if (!pname) goto done;
        PyObject *msg = ri_fmt("  💰 %S 交给 %S：%S", name, sname, pname);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
    }
done:
    Py_XDECREF(pick); Py_XDECREF(labels); Py_XDECREF(idx); Py_XDECREF(isp);
    Py_XDECREF(sname); Py_XDECREF(pname); Py_XDECREF(pool); Py_XDECREF(hand); Py_XDECREF(name);
    return rc;
}

static int
ri_b_jiaoqiu_discard5(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)caster; (void)key; (void)data; (void)duration;
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    if (!hand || !name) { Py_XDECREF(hand); Py_XDECREF(name); return -1; }
    PyObject *pool = ri_five_star_pool(hand);
    if (!pool) { Py_DECREF(hand); Py_DECREF(name); return -1; }
    if (PyList_GET_SIZE(pool) == 0) {
        PyObject *msg = ri_fmt("  %S 没有五星角色可弃", name);
        Py_DECREF(pool); Py_DECREF(hand); Py_DECREF(name);
        if (!msg) return -1;
        return ri_say_msg(game, msg);
    }
    int rc = -1;
    PyObject *pick = NULL, *labels = NULL, *idx = NULL, *isp = NULL, *pname = NULL;
    isp = PyObject_GetAttrString(tgt, "is_player");
    if (!isp) goto done;
    int ipt = PyObject_IsTrue(isp);
    if (ipt < 0) goto done;
    if (ipt) {
        labels = ri_labels_for_pool(pool);
        if (!labels) goto done;
        idx = ri_ask_ui(game, labels, "选择一张五星角色弃掉");
        if (!idx) goto done;
        Py_ssize_t ii = 0;
        if (idx != Py_None) {
            ii = PyNumber_AsSsize_t(idx, PyExc_IndexError);
            if (ii == -1 && PyErr_Occurred()) goto done;
        }
        if (ii < 0 || ii >= PyList_GET_SIZE(pool)) { PyErr_SetString(PyExc_IndexError, "pool index"); goto done; }
        pick = Py_NewRef(PyList_GET_ITEM(pool, ii));
    } else {
        PyObject *rng = PyObject_GetAttrString(game, "rng");
        if (!rng) goto done;
        pick = ri_call1(rng, "choice", pool);
        Py_DECREF(rng);
        if (!pick) goto done;
    }
    {
        PyObject *cards = PyList_New(1);
        if (!cards) goto done;
        PyList_SET_ITEM(cards, 0, Py_NewRef(pick));
        int dr = discard_cards_impl(game, tgt, cards, s2_discard);
        Py_DECREF(cards);
        if (dr < 0) goto done;
        pname = PyObject_GetAttrString(pick, "name");
        if (!pname) goto done;
        PyObject *msg = ri_fmt("  🔥 %S 弃掉五星角色：%S", name, pname);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
    }
done:
    Py_XDECREF(pick); Py_XDECREF(labels); Py_XDECREF(idx); Py_XDECREF(isp); Py_XDECREF(pname);
    Py_XDECREF(pool); Py_XDECREF(hand); Py_XDECREF(name);
    return rc;
}

static int
ri_b_cleanse_hit(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)caster; (void)key; (void)data; (void)duration;
    PyObject *effs = PyObject_GetAttrString(tgt, "effects");
    PyObject *assets_obj = PyObject_GetAttrString(game, "assets");
    PyObject *assets = assets_obj ? PyObject_GetAttrString(assets_obj, "effect_by_key") : NULL;
    Py_XDECREF(assets_obj);
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    if (!effs || !assets || !name) { Py_XDECREF(effs); Py_XDECREF(assets); Py_XDECREF(name); return -1; }
    PyObject *removed = PyList_New(0);
    if (!removed) { Py_DECREF(effs); Py_DECREF(assets); Py_DECREF(name); return -1; }
    Py_ssize_t en = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    int rc = -1;
    for (Py_ssize_t i = 0; i < en; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *ekey = PyObject_GetAttrString(e, "key");
        if (!ekey) goto done;
        PyObject *meta = PyObject_GetItem(assets, ekey);
        Py_DECREF(ekey);
        if (!meta) goto done;
        PyObject *kind = PyDict_Check(meta) ? PyDict_GetItemString(meta, "kind") : NULL;
        int isdeb = (kind && PyUnicode_Check(kind) && strcmp(PyUnicode_AsUTF8(kind), "debuff") == 0);
        Py_DECREF(meta);
        if (isdeb && PyList_Append(removed, e) < 0) goto done;
    }
    PyObject *by = PyDict_New();
    if (!by) goto done;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(removed); i++) {
        PyObject *e = PyList_GET_ITEM(removed, i);
        PyObject *st = PyObject_GetAttrString(e, "source_team");
        if (!st) { Py_DECREF(by); goto done; }
        long long stv = 0;
        int br = obj_to_ll(st, &stv);
        Py_DECREF(st);
        if (br < 0) { Py_DECREF(by); goto done; }
        if (stv >= 0) {
            PyObject *kobj = PyLong_FromLongLong(stv);
            if (!kobj) { Py_DECREF(by); goto done; }
            PyObject *old = PyDict_GetItemWithError(by, kobj);
            if (!old) {
                if (PyErr_Occurred()) { Py_DECREF(kobj); Py_DECREF(by); goto done; }
                PyObject *one = PyLong_FromLong(1);
                if (!one || PyDict_SetItem(by, kobj, one) < 0) { Py_XDECREF(one); Py_DECREF(kobj); Py_DECREF(by); goto done; }
                Py_DECREF(one);
            } else {
                long long ov = PyLong_AsLongLong(old);
                if (ov == -1 && PyErr_Occurred()) { Py_DECREF(kobj); Py_DECREF(by); goto done; }
                PyObject *nv = PyLong_FromLongLong(ov + 1);
                if (!nv || PyDict_SetItem(by, kobj, nv) < 0) { Py_XDECREF(nv); Py_DECREF(kobj); Py_DECREF(by); goto done; }
                Py_DECREF(nv);
            }
            Py_DECREF(kobj);
        }
        PyObject *rm = ri_call1(effs, "remove", e);
        if (!rm) { Py_DECREF(by); goto done; }
        Py_DECREF(rm);
    }
    {
        PyObject *cnt = PyLong_FromSsize_t(PyList_GET_SIZE(removed));
        if (!cnt) { Py_DECREF(by); goto done; }
        PyObject *msg = ri_fmt("  ✨ %S 清除了 %S 层负面效果", name, cnt);
        Py_DECREF(cnt);
        if (!msg) { Py_DECREF(by); goto done; }
        int sr = ri_say_msg(game, msg);
        if (sr < 0) { Py_DECREF(by); goto done; }
    }
    {
        PyObject *kobj, *vobj;
        Py_ssize_t pos = 0;
        int bad = 0;
        while (PyDict_Next(by, &pos, &kobj, &vobj)) {
            PyObject *t = team_by_tid_impl(game, kobj);
            if (!t) { bad = 1; break; }
            if (t == Py_None) { Py_DECREF(t); continue; }
            int alive = 0;
            if (ri_team_alive(t, &alive) < 0) { Py_DECREF(t); bad = 1; break; }
            if (!alive || t == src) { Py_DECREF(t); continue; }
            long long cntv = 0;
            if (obj_to_ll(vobj, &cntv) < 0) { Py_DECREF(t); bad = 1; break; }
            for (long long q = 0; q < cntv; q++) {
                if (ri_apply_ll(game, ctx, t, 1, 0, 0, 0) < 0) { bad = 1; break; }
            }
            Py_DECREF(t);
            if (bad) break;
        }
        Py_DECREF(by);
        if (bad) goto done;
    }
    rc = 0;
done:
    Py_XDECREF(removed); Py_DECREF(effs); Py_DECREF(assets); Py_DECREF(name);
    return rc;
}

static int
ri_b_happy_t_ult(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)tgt; (void)key; (void)data; (void)duration;
    PyObject *enemies = alive_enemies_impl(game, src);
    if (!enemies) return -1;
    PyObject *ultk = ri_kind("ult");
    int rc = -1;
    Py_ssize_t n = PyList_GET_SIZE(enemies);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PyList_GET_ITEM(enemies, i);
        long long stacks = 0;
        if (ri_effect_sum_ll(t, "HAPPY_T", &stacks) < 0) goto done;
        if (stacks <= 0) continue;
        PyObject *so = PyLong_FromLongLong(stacks);
        if (!so) goto done;
        PyObject *drawn = draw_cards_impl(game, src, so, 0);
        Py_DECREF(so);
        if (!drawn) goto done;
        Py_DECREF(drawn);
        PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t);
        if (!ctx2) goto done;
        int ar = ri_apply_ll(game, ctx2, t, 0, stacks, 0, 0);
        Py_DECREF(ctx2);
        if (ar < 0) goto done;
    }
    rc = 0;
done:
    Py_DECREF(enemies);
    return rc;
}

static int
ri_b_omen_ult(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)tgt; (void)key; (void)data; (void)duration;
    PyObject *enemies = alive_enemies_impl(game, src);
    PyObject *omk = PyUnicode_FromString("OMEN");
    PyObject *one = PyLong_FromLong(1);
    PyObject *zero = PyLong_FromLong(0);
    PyObject *uid = PyObject_GetAttrString(caster, "uid");
    PyObject *tid = PyObject_GetAttrString(src, "tid");
    if (!enemies || !omk || !one || !zero || !uid || !tid) {
        Py_XDECREF(enemies); Py_XDECREF(omk); Py_XDECREF(one); Py_XDECREF(zero); Py_XDECREF(uid); Py_XDECREF(tid);
        return -1;
    }
    PyObject *ultk = ri_kind("ult");
    int rc = -1;
    Py_ssize_t n = PyList_GET_SIZE(enemies);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PyList_GET_ITEM(enemies, i);
        long long had = 0;
        if (ri_effect_sum_ll(t, "OMEN", &had) < 0) goto done;
        PyObject *ae = add_effect_impl(game, t, omk, one, zero, uid, tid);
        if (!ae) goto done;
        Py_DECREF(ae);
        long long now = 0;
        if (ri_effect_sum_ll(t, "OMEN", &now) < 0) goto done;
        if (had >= 1) {
            PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t);
            if (!ctx2) goto done;
            int ar = ri_apply_ll(game, ctx2, t, 0, now, 0, 0);
            Py_DECREF(ctx2);
            if (ar < 0) goto done;
        }
    }
    rc = 0;
done:
    Py_XDECREF(enemies); Py_XDECREF(omk); Py_XDECREF(one); Py_XDECREF(zero); Py_XDECREF(uid); Py_XDECREF(tid);
    return rc;
}

static int
ri_b_cipher_ult(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)tgt; (void)key; (void)data; (void)duration;
    PyObject *enemies = alive_enemies_impl(game, src);
    if (!enemies) return -1;
    PyObject *one = PyLong_FromLong(1);
    if (!one) { Py_DECREF(enemies); return -1; }
    PyObject *ultk = ri_kind("ult");
    int rc = -1;
    Py_ssize_t n = PyList_GET_SIZE(enemies);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PyList_GET_ITEM(enemies, i);
        long long stacks = 0;
        if (ri_effect_sum_ll(t, "PATRON", &stacks) < 0) goto done;
        if (stacks <= 0) continue;
        PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t);
        if (!ctx2) goto done;
        int ar = ri_apply_ll(game, ctx2, t, -(stacks / 2), 0, stacks, 1);
        Py_DECREF(ctx2);
        if (ar < 0) goto done;
        PyObject *dr = draw_cards_impl(game, src, one, 0);
        if (!dr) goto done;
        Py_DECREF(dr);
    }
    rc = 0;
done:
    Py_DECREF(one); Py_DECREF(enemies);
    return rc;
}

static int
ri_b_sw999_ult(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)tgt; (void)key; (void)data; (void)duration;
    PyObject *hand = PyObject_GetAttrString(src, "hand");
    if (!hand) return -1;
    Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    Py_DECREF(hand);
    long long n = (long long)((double)hn * 0.6);
    if (n <= 0) {
        PyObject *msg = PyUnicode_FromString("  手牌太少，狼尊终结技没有造成伤害");
        if (!msg) return -1;
        return ri_say_msg(game, msg);
    }
    PyObject *enemies = alive_enemies_impl(game, src);
    PyObject *discard = PyObject_GetAttrString(game, "discard_pile");
    PyObject *src_hand = PyObject_GetAttrString(src, "hand");
    if (!enemies || !discard || !src_hand) { Py_XDECREF(enemies); Py_XDECREF(discard); Py_XDECREF(src_hand); return -1; }
    PyObject *ultk = ri_kind("ult");
    int rc = -1;
    Py_ssize_t en = PyList_GET_SIZE(enemies);
    for (Py_ssize_t i = 0; i < en; i++) {
        PyObject *t = PyList_GET_ITEM(enemies, i);
        PyObject *thand = PyObject_GetAttrString(t, "hand");
        if (!thand) goto done;
        PyObject *before = PySequence_List(thand);
        Py_DECREF(thand);
        if (!before) goto done;
        PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t);
        if (!ctx2) { Py_DECREF(before); goto done; }
        int ar = ri_apply_ll(game, ctx2, t, n, 0, 0, 0);
        Py_DECREF(ctx2);
        if (ar < 0) { Py_DECREF(before); goto done; }
        int alive = 0;
        if (ri_team_alive(t, &alive) < 0) { Py_DECREF(before); goto done; }
        if (!alive) {
            PyObject *stolen = PyList_New(0);
            if (!stolen) { Py_DECREF(before); goto done; }
            Py_ssize_t bn = PyList_GET_SIZE(before);
            for (Py_ssize_t j = 0; j < bn; j++) {
                PyObject *c = PyList_GET_ITEM(before, j);
                int has = PySequence_Contains(discard, c);
                if (has < 0) { Py_DECREF(stolen); Py_DECREF(before); goto done; }
                if (has && PyList_Append(stolen, c) < 0) { Py_DECREF(stolen); Py_DECREF(before); goto done; }
            }
            Py_ssize_t sn = PyList_GET_SIZE(stolen);
            for (Py_ssize_t j = 0; j < sn; j++) {
                PyObject *c = PyList_GET_ITEM(stolen, j);
                PyObject *rm = ri_call1(discard, "remove", c);
                if (!rm) { Py_DECREF(stolen); Py_DECREF(before); goto done; }
                Py_DECREF(rm);
            }
            if (sn > 0) {
                PyObject *ext = ri_call1(src_hand, "extend", stolen);
                if (!ext) { Py_DECREF(stolen); Py_DECREF(before); goto done; }
                Py_DECREF(ext);
                if (ri_call2_void(game, "on_team_gain_cards", src, stolen) < 0) { Py_DECREF(stolen); Py_DECREF(before); goto done; }
                PyObject *tname = PyObject_GetAttrString(t, "name");
                PyObject *cnt = PyLong_FromSsize_t(sn);
                PyObject *msg = (tname && cnt) ? ri_fmt("  🫳 狼尊窃取了 %S 的 %S 张手牌", tname, cnt) : NULL;
                Py_XDECREF(tname); Py_XDECREF(cnt);
                if (!msg) { Py_DECREF(stolen); Py_DECREF(before); goto done; }
                int sr = ri_say_msg(game, msg);
                if (sr < 0) { Py_DECREF(stolen); Py_DECREF(before); goto done; }
            }
            Py_DECREF(stolen);
        }
        Py_DECREF(before);
    }
    rc = 0;
done:
    Py_XDECREF(enemies); Py_XDECREF(discard); Py_XDECREF(src_hand);
    return rc;
}

static int
ri_b_evanescia_ult(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)tgt; (void)key; (void)data; (void)duration;
    PyObject *st = PyObject_GetAttrString(src, "stolen_this_turn");
    if (!st) return -1;
    PyObject *snap = PySequence_List(st);
    Py_DECREF(st);
    if (!snap) return -1;
    PyObject *ultk = ri_kind("ult");
    int rc = -1;
    Py_ssize_t n = PyList_GET_SIZE(snap);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *it = PyList_GET_ITEM(snap, i);
        if (!PyTuple_Check(it) || PyTuple_GET_SIZE(it) < 2) continue;
        PyObject *tid = PyTuple_GET_ITEM(it, 0);
        PyObject *cnt = PyTuple_GET_ITEM(it, 1);
        long long cv = 0;
        if (obj_to_ll(cnt, &cv) < 0) goto done;
        PyObject *t = team_by_tid_impl(game, tid);
        if (!t) goto done;
        if (t != Py_None) {
            int alive = 0;
            if (ri_team_alive(t, &alive) < 0) { Py_DECREF(t); goto done; }
            if (alive) {
                for (long long q = 0; q < cv; q++) {
                    PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t);
                    if (!ctx2) { Py_DECREF(t); goto done; }
                    int ar = ri_apply_ll(game, ctx2, t, 0, 1, 0, 0);
                    Py_DECREF(ctx2);
                    if (ar < 0) { Py_DECREF(t); goto done; }
                }
            }
        }
        Py_DECREF(t);
    }
    rc = 0;
done:
    Py_DECREF(snap);
    return rc;
}

static int
ri_b_welt_bounce(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)tgt; (void)key; (void)duration;
    long long n = 0;
    if (obj_to_ll(data, &n) < 0) return -1;
    PyObject *enemies = alive_enemies_impl(game, src);
    PyObject *rng = PyObject_GetAttrString(game, "rng");
    if (!enemies || !rng) { Py_XDECREF(enemies); Py_XDECREF(rng); return -1; }
    PyObject *skillk = ri_kind("skill");
    int rc = -1;
    for (long long q = 0; q < n; q++) {
        PyObject *nf = PyList_New(0);
        if (!nf) goto done;
        Py_ssize_t en = PyList_GET_SIZE(enemies);
        for (Py_ssize_t i = 0; i < en; i++) {
            PyObject *t = PyList_GET_ITEM(enemies, i);
            int alive = 0;
            if (ri_team_alive(t, &alive) < 0) { Py_DECREF(nf); goto done; }
            if (alive && PyList_Append(nf, t) < 0) { Py_DECREF(nf); goto done; }
        }
        Py_DECREF(enemies);
        enemies = nf;
        if (PyList_GET_SIZE(enemies) == 0) break;
        PyObject *t = ri_call1(rng, "choice", enemies);
        if (!t) goto done;
        PyObject *ctx2 = ri_make_ctx(game, src, caster, skillk, t);
        if (!ctx2) { Py_DECREF(t); goto done; }
        int ar = ri_apply_ll(game, ctx2, t, 0, 1, 0, 0);
        Py_DECREF(ctx2); Py_DECREF(t);
        if (ar < 0) goto done;
    }
    rc = 0;
done:
    Py_XDECREF(enemies); Py_XDECREF(rng);
    return rc;
}

static PyObject *
ri_hand_labels(PyObject *hand, int with_index)
{
    PyObject *labels = PyList_New(0);
    if (!labels) return NULL;
    Py_ssize_t n = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *b = ri_call0(PyList_GET_ITEM(hand, i), "brief");
        if (!b) { Py_DECREF(labels); return NULL; }
        PyObject *lab = b;
        if (with_index) {
            PyObject *idx = PyLong_FromSsize_t(i + 1);
            if (!idx) { Py_DECREF(b); Py_DECREF(labels); return NULL; }
            lab = ri_fmt("[%S] %U", idx, b);
            Py_DECREF(idx); Py_DECREF(b);
            if (!lab) { Py_DECREF(labels); return NULL; }
        }
        int ap = PyList_Append(labels, lab);
        Py_DECREF(lab);
        if (ap < 0) { Py_DECREF(labels); return NULL; }
    }
    return labels;
}

static int
ri_idx_or_zero(PyObject *idx, Py_ssize_t n, Py_ssize_t *out)
{
    if (idx == Py_None) { *out = 0; return 0; }
    Py_ssize_t ii = PyNumber_AsSsize_t(idx, PyExc_IndexError);
    if (ii == -1 && PyErr_Occurred()) return -1;
    if (ii < 0 || ii >= n) { *out = 0; return 0; }
    *out = ii;
    return 0;
}

static int
ri_b_bailu_revive(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)caster; (void)tgt; (void)key; (void)data; (void)duration;
    PyObject *teams = PyObject_GetAttrString(game, "teams");
    if (!teams) return -1;
    PyObject *dead = PyList_New(0);
    if (!dead) { Py_DECREF(teams); return -1; }
    Py_ssize_t tn = PyList_Check(teams) ? PyList_GET_SIZE(teams) : 0;
    int rc = -1;
    for (Py_ssize_t i = 0; i < tn; i++) {
        PyObject *t = PyList_GET_ITEM(teams, i);
        int alive = 0;
        if (ri_team_alive(t, &alive) < 0) { Py_DECREF(dead); Py_DECREF(teams); return -1; }
        if (!alive && t != src) {
            if (PyList_Append(dead, t) < 0) { Py_DECREF(dead); Py_DECREF(teams); return -1; }
        }
    }
    Py_DECREF(teams);
    if (PyList_GET_SIZE(dead) == 0) {
        Py_DECREF(dead);
        PyObject *msg = PyUnicode_FromString("  没有可复活的队伍");
        if (!msg) return -1;
        return ri_say_msg(game, msg);
    }
    PyObject *isp = PyObject_GetAttrString(src, "is_player");
    PyObject *pick = NULL, *labels = NULL, *idx = NULL;
    if (!isp) goto done;
    int ipt = PyObject_IsTrue(isp);
    if (ipt < 0) goto done;
    if (ipt) {
        labels = PyList_New(0);
        if (!labels) goto done;
        Py_ssize_t dn = PyList_GET_SIZE(dead);
        PyObject *zero = PyLong_FromLong(0);
        if (!zero) goto done;
        for (Py_ssize_t i = 0; i < dn; i++) {
            PyObject *t = PyList_GET_ITEM(dead, i);
            PyObject *tnm = PyObject_GetAttrString(t, "name");
            PyObject *tisp = PyObject_GetAttrString(t, "is_player");
            PyObject *ttid = PyObject_GetAttrString(t, "tid");
            if (!tnm || !tisp || !ttid) { Py_XDECREF(tnm); Py_XDECREF(tisp); Py_XDECREF(ttid); Py_DECREF(zero); goto done; }
            int tip = PyObject_IsTrue(tisp);
            Py_DECREF(tisp);
            if (tip < 0) { Py_DECREF(tnm); Py_DECREF(ttid); Py_DECREF(zero); goto done; }
            int tid0 = PyObject_RichCompareBool(ttid, zero, Py_EQ);
            Py_DECREF(ttid);
            if (tid0 < 0) { Py_DECREF(tnm); Py_DECREF(zero); goto done; }
            const char *inner = (!tip && tid0) ? "己方" : (tip ? "敌方" : "友方");
            PyObject *lab = ri_fmt("%S(%s)", tnm, inner);
            Py_DECREF(tnm);
            if (!lab) { Py_DECREF(zero); goto done; }
            int ap = PyList_Append(labels, lab);
            Py_DECREF(lab);
            if (ap < 0) { Py_DECREF(zero); goto done; }
        }
        Py_DECREF(zero);
        idx = ri_ask_ui(game, labels, "选择复活的队伍");
        if (!idx) goto done;
        Py_ssize_t ii = 0;
        if (idx != Py_None) {
            ii = PyNumber_AsSsize_t(idx, PyExc_IndexError);
            if (ii == -1 && PyErr_Occurred()) goto done;
        }
        if (ii < 0 || ii >= PyList_GET_SIZE(dead)) { PyErr_SetString(PyExc_IndexError, "dead index"); goto done; }
        pick = Py_NewRef(PyList_GET_ITEM(dead, ii));
    } else {
        pick = Py_NewRef(PyList_GET_ITEM(dead, 0));
    }
    {
        Py_ssize_t n = (pick == src) ? 10 : 7;
        if (PyObject_SetAttrString(pick, "alive", Py_True) < 0) goto done;
        PyObject *av = ri_call0(pick, "action_value");
        if (!av) goto done;
        int sr = PyObject_SetAttrString(pick, "av", av);
        Py_DECREF(av);
        if (sr < 0) goto done;
        PyObject *nobj = PyLong_FromSsize_t(n);
        if (!nobj) goto done;
        PyObject *drawn = draw_cards_impl(game, pick, nobj, 0);
        if (!drawn) { Py_DECREF(nobj); goto done; }
        Py_DECREF(drawn);
        PyObject *pnm = PyObject_GetAttrString(pick, "name");
        if (!pnm) { Py_DECREF(nobj); goto done; }
        PyObject *msg = ri_fmt("  ✨ 白露复活了 %S（获得 %S 张牌）", pnm, nobj);
        Py_DECREF(pnm); Py_DECREF(nobj);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
    }
done:
    Py_XDECREF(pick); Py_XDECREF(labels); Py_XDECREF(idx); Py_XDECREF(isp);
    Py_XDECREF(dead);
    return rc;
}

static int
ri_b_doctor_ult(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)key; (void)data; (void)duration;
    int alive = 0;
    if (ri_team_alive(tgt, &alive) < 0) return -1;
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    if (!hand) return -1;
    if (!alive || PyList_GET_SIZE(hand) == 0) { Py_DECREF(hand); return 0; }
    PyObject *isp = PyObject_GetAttrString(src, "is_player");
    if (!isp) { Py_DECREF(hand); return -1; }
    int ipt = PyObject_IsTrue(isp);
    Py_DECREF(isp);
    if (ipt < 0) { Py_DECREF(hand); return -1; }
    PyObject *pick = NULL, *labels = NULL, *idx = NULL, *msg = NULL;
    int rc = -1;
    if (ipt) {
        {
            PyObject *ilabels = ri_hand_labels(hand, 1);
            if (!ilabels) goto done;
            PyObject *sep2 = PyUnicode_FromString("  ");
            if (!sep2) { Py_DECREF(ilabels); goto done; }
            PyObject *joined = PyUnicode_Join(sep2, ilabels);
            Py_DECREF(sep2); Py_DECREF(ilabels);
            if (!joined) goto done;
            msg = ri_fmt("  👁 目标手牌：%U", joined);
            Py_DECREF(joined);
            if (!msg) goto done;
            if (ri_say_msg(game, msg) < 0) goto done;
            msg = NULL;
        }
        labels = ri_hand_labels(hand, 0);
        if (!labels) goto done;
        idx = ri_ask_ui(game, labels, "选择一张加入你的手牌");
        if (!idx) goto done;
        Py_ssize_t ii = 0;
        if (ri_idx_or_zero(idx, PyList_GET_SIZE(hand), &ii) < 0) goto done;
        pick = Py_NewRef(PyList_GET_ITEM(hand, ii));
    } else {
        /* max(hand, key=lambda c: (c.stars, c.energy)) */
        Py_ssize_t hn = PyList_GET_SIZE(hand);
        PyObject *best = PyList_GET_ITEM(hand, 0);
        PyObject *best_key = NULL;
        for (Py_ssize_t i = 0; i < hn; i++) {
            PyObject *c = PyList_GET_ITEM(hand, i);
            PyObject *stars = PyObject_GetAttrString(c, "stars");
            PyObject *energy = PyObject_GetAttrString(c, "energy");
            if (!stars || !energy) { Py_XDECREF(stars); Py_XDECREF(energy); Py_XDECREF(best_key); goto done; }
            PyObject *keyt = PyTuple_Pack(2, stars, energy);
            Py_DECREF(stars); Py_DECREF(energy);
            if (!keyt) { Py_XDECREF(best_key); goto done; }
            if (!best_key) {
                best_key = keyt;
                best = c;
            } else {
                int gt = PyObject_RichCompareBool(keyt, best_key, Py_GT);
                if (gt < 0) { Py_DECREF(keyt); Py_DECREF(best_key); goto done; }
                if (gt) {
                    Py_SETREF(best_key, keyt);
                    best = c;
                } else {
                    Py_DECREF(keyt);
                }
            }
        }
        Py_XDECREF(best_key);
        pick = Py_NewRef(best);
    }
    {
        PyObject *rm = ri_call1(hand, "remove", pick);
        if (!rm) goto done;
        Py_DECREF(rm);
        PyObject *one = PyLong_FromLong(1);
        if (!one) goto done;
        int lr = ri_call2_void(game, "on_team_lose_cards", tgt, one);
        Py_DECREF(one);
        if (lr < 0) goto done;
        PyObject *shand = PyObject_GetAttrString(src, "hand");
        if (!shand) goto done;
        int ap = PyList_Append(shand, pick);
        Py_DECREF(shand);
        if (ap < 0) goto done;
        PyObject *one_list = PyList_New(1);
        if (!one_list) goto done;
        PyList_SET_ITEM(one_list, 0, Py_NewRef(pick));
        int gr = ri_call2_void(game, "on_team_gain_cards", src, one_list);
        Py_DECREF(one_list);
        if (gr < 0) goto done;
        PyObject *pnm = PyObject_GetAttrString(pick, "name");
        if (!pnm) goto done;
        msg = ri_fmt("  🤲 真理医生拿走：%S", pnm);
        Py_DECREF(pnm);
        if (!msg) goto done;
        if (ri_say_msg(game, msg) < 0) goto done;
        msg = NULL;
    }
    if (PyList_GET_SIZE(hand) > 0) {
        PyObject *pick2 = NULL;
        if (ipt) {
            Py_CLEAR(labels); Py_CLEAR(idx);
            labels = ri_hand_labels(hand, 0);
            if (!labels) goto done;
            idx = ri_ask_ui(game, labels, "再选择目标一张弃掉");
            if (!idx) goto done;
            Py_ssize_t ii = 0;
            if (ri_idx_or_zero(idx, PyList_GET_SIZE(hand), &ii) < 0) goto done;
            pick2 = Py_NewRef(PyList_GET_ITEM(hand, ii));
        } else {
            PyObject *rng = PyObject_GetAttrString(game, "rng");
            if (!rng) goto done;
            pick2 = ri_call1(rng, "choice", hand);
            Py_DECREF(rng);
            if (!pick2) goto done;
        }
        PyObject *cards = PyList_New(1);
        if (!cards) { Py_DECREF(pick2); goto done; }
        PyList_SET_ITEM(cards, 0, Py_NewRef(pick2));
        int dr = discard_cards_impl(game, tgt, cards, s2_discard);
        Py_DECREF(cards);
        if (dr < 0) { Py_DECREF(pick2); goto done; }
        PyObject *p2nm = PyObject_GetAttrString(pick2, "name");
        Py_DECREF(pick2);
        if (!p2nm) goto done;
        msg = ri_fmt("  🗑 弃掉：%S", p2nm);
        Py_DECREF(p2nm);
        if (!msg) goto done;
        if (ri_say_msg(game, msg) < 0) goto done;
        msg = NULL;
    }
    if (PyList_GET_SIZE(hand) == 0) {
        if (p11_handle_death(game, tgt, src, caster, Py_None) < 0) goto done;
    }
    rc = 0;
done:
    Py_XDECREF(pick); Py_XDECREF(labels); Py_XDECREF(idx); Py_XDECREF(msg); Py_XDECREF(hand);
    return rc;
}

static int
ri_b_sword_ult(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)tgt; (void)key; (void)data; (void)duration;
    long long stacks = 0;
    if (ri_effect_sum_ll(src, "SWORD_HEART", &stacks) < 0) return -1;
    if (ri_clear_team_effect(src, "SWORD_HEART") < 0) return -1;
    if (stacks <= 0) {
        PyObject *msg = PyUnicode_FromString("  ⚔ 没有剑心可爆发");
        if (!msg) return -1;
        return ri_say_msg(game, msg);
    }
    PyObject *rng = PyObject_GetAttrString(game, "rng");
    if (!rng) return -1;
    PyObject *ultk = ri_kind("ult");
    int rc = -1;
    for (long long q = 0; q < stacks; q++) {
        PyObject *enemies = alive_enemies_impl(game, src);
        if (!enemies) goto done;
        PyObject *fl = PyList_New(0);
        if (!fl) { Py_DECREF(enemies); goto done; }
        Py_ssize_t en = PyList_GET_SIZE(enemies);
        for (Py_ssize_t i = 0; i < en; i++) {
            PyObject *t = PyList_GET_ITEM(enemies, i);
            int alive = 0;
            if (ri_team_alive(t, &alive) < 0) { Py_DECREF(fl); Py_DECREF(enemies); goto done; }
            if (alive && PyList_Append(fl, t) < 0) { Py_DECREF(fl); Py_DECREF(enemies); goto done; }
        }
        Py_DECREF(enemies);
        if (PyList_GET_SIZE(fl) == 0) { Py_DECREF(fl); break; }
        PyObject *t = ri_call1(rng, "choice", fl);
        Py_DECREF(fl);
        if (!t) goto done;
        PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t);
        if (!ctx2) { Py_DECREF(t); goto done; }
        PyObject *tnm = PyObject_GetAttrString(t, "name");
        PyObject *msg = tnm ? ri_fmt("  ⚔ 剑心爆发：对 %S 2+0+0", tnm) : NULL;
        Py_XDECREF(tnm);
        if (!msg) { Py_DECREF(ctx2); Py_DECREF(t); goto done; }
        int sr = ri_say_msg(game, msg);
        if (sr < 0) { Py_DECREF(ctx2); Py_DECREF(t); goto done; }
        int ar = ri_apply_ll(game, ctx2, t, 2, 0, 0, 0);
        Py_DECREF(ctx2); Py_DECREF(t);
        if (ar < 0) goto done;
    }
    {
        int alive = 0;
        if (ri_team_alive(src, &alive) < 0) goto done;
        if (alive) {
            PyObject *shields = PyObject_GetAttrString(src, "shields");
            PyObject *uid = PyObject_GetAttrString(caster, "uid");
            PyObject *amt = PyLong_FromLongLong(2 * stacks);
            PyObject *sh = (shields && uid && amt) ? ri_make_shield(amt, uid) : NULL;
            Py_XDECREF(uid);
            if (sh && shields) {
                int ap = PyList_Append(shields, sh);
                if (ap < 0) { Py_DECREF(sh); Py_XDECREF(shields); Py_XDECREF(amt); goto done; }
            }
            Py_XDECREF(sh);
            Py_XDECREF(shields);
            if (!amt) goto done;
            {
                PyObject *msg = ri_fmt("  🛡 云璃获得 %S 护盾", amt);
                Py_DECREF(amt);
                if (!msg || ri_say_msg(game, msg) < 0) goto done;
            }
        }
    }
    rc = 0;
done:
    Py_DECREF(rng);
    return rc;
}

static int
ri_b_gem_burst(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)tgt; (void)key; (void)data; (void)duration;
    long long stacks = 0;
    if (ri_effect_sum_ll(src, "GEM_ENERGY", &stacks) < 0) return -1;
    if (ri_clear_team_effect(src, "GEM_ENERGY") < 0) return -1;
    if (stacks <= 0) {
        PyObject *msg = PyUnicode_FromString("  💎 没有宝石能量");
        if (!msg) return -1;
        return ri_say_msg(game, msg);
    }
    PyObject *rng = PyObject_GetAttrString(game, "rng");
    if (!rng) return -1;
    PyObject *ultk = ri_kind("ult");
    int rc = -1;
    for (long long q = 0; q < stacks; q++) {
        PyObject *enemies = alive_enemies_impl(game, src);
        if (!enemies) goto done;
        PyObject *fl = PyList_New(0);
        if (!fl) { Py_DECREF(enemies); goto done; }
        Py_ssize_t en = PyList_GET_SIZE(enemies);
        for (Py_ssize_t i = 0; i < en; i++) {
            PyObject *t = PyList_GET_ITEM(enemies, i);
            int alive = 0;
            if (ri_team_alive(t, &alive) < 0) { Py_DECREF(fl); Py_DECREF(enemies); goto done; }
            if (alive && PyList_Append(fl, t) < 0) { Py_DECREF(fl); Py_DECREF(enemies); goto done; }
        }
        Py_DECREF(enemies);
        if (PyList_GET_SIZE(fl) == 0) { Py_DECREF(fl); break; }
        PyObject *t = ri_call1(rng, "choice", fl);
        Py_DECREF(fl);
        if (!t) goto done;
        PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t);
        if (!ctx2) { Py_DECREF(t); goto done; }
        PyObject *tnm = PyObject_GetAttrString(t, "name");
        PyObject *msg = tnm ? ri_fmt("  💎 宝石轰炸：对 %S 2+0+0", tnm) : NULL;
        Py_XDECREF(tnm);
        if (!msg) { Py_DECREF(ctx2); Py_DECREF(t); goto done; }
        int sr = ri_say_msg(game, msg);
        if (sr < 0) { Py_DECREF(ctx2); Py_DECREF(t); goto done; }
        int ar = ri_apply_ll(game, ctx2, t, 2, 0, 0, 0);
        Py_DECREF(ctx2); Py_DECREF(t);
        if (ar < 0) goto done;
    }
    rc = 0;
done:
    Py_DECREF(rng);
    return rc;
}

typedef struct { long long tid; double mf, kf; } ri_rin_acc;

static int
ri_b_rin_bounce(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)tgt; (void)key; (void)duration;
    long long n = 0;
    if (obj_to_ll(data, &n) < 0) return -1;
    if (n <= 0) return 0;
    PyObject *rng = PyObject_GetAttrString(game, "rng");
    if (!rng) return -1;
    ri_rin_acc *acc = NULL;
    size_t na = 0, cap = 0;
    int rc = -1;
    for (long long q = 0; q < n; q++) {
        PyObject *enemies = alive_enemies_impl(game, src);
        if (!enemies) goto done;
        PyObject *fl = PyList_New(0);
        if (!fl) { Py_DECREF(enemies); goto done; }
        Py_ssize_t en = PyList_GET_SIZE(enemies);
        for (Py_ssize_t i = 0; i < en; i++) {
            PyObject *t = PyList_GET_ITEM(enemies, i);
            int alive = 0;
            if (ri_team_alive(t, &alive) < 0) { Py_DECREF(fl); Py_DECREF(enemies); goto done; }
            if (alive && PyList_Append(fl, t) < 0) { Py_DECREF(fl); Py_DECREF(enemies); goto done; }
        }
        Py_DECREF(enemies);
        if (PyList_GET_SIZE(fl) == 0) { Py_DECREF(fl); break; }
        PyObject *t = ri_call1(rng, "choice", fl);
        Py_DECREF(fl);
        if (!t) goto done;
        PyObject *tid = PyObject_GetAttrString(t, "tid");
        Py_DECREF(t);
        if (!tid) goto done;
        long long tv = 0;
        int br = obj_to_ll(tid, &tv);
        Py_DECREF(tid);
        if (br < 0) goto done;
        size_t idx = 0;
        for (; idx < na; idx++) if (acc[idx].tid == tv) break;
        if (idx == na) {
            if (na == cap) {
                size_t nc = cap ? cap * 2 : 8;
                ri_rin_acc *np = realloc(acc, nc * sizeof(ri_rin_acc));
                if (!np) { PyErr_NoMemory(); goto done; }
                acc = np; cap = nc;
            }
            acc[na].tid = tv; acc[na].mf = 0.0; acc[na].kf = 0.0; na++;
        }
        acc[idx].mf += 0.3 + 0.0;
        acc[idx].kf += 0.1;
    }
    PyObject *kind = PyObject_GetAttrString(ctx, "kind");
    if (!kind) goto done;
    PyObject *bi = PyEval_GetBuiltins();
    PyObject *rfn = bi ? PyDict_GetItemString(bi, "round") : NULL;
    if (!rfn) { Py_DECREF(kind); goto done; }
    for (size_t a = 0; a < na; a++) {
        PyObject *tido = PyLong_FromLongLong(acc[a].tid);
        if (!tido) { Py_DECREF(kind); goto done; }
        PyObject *t = team_by_tid_impl(game, tido);
        Py_DECREF(tido);
        if (!t) { Py_DECREF(kind); goto done; }
        int skip = 0;
        if (t == Py_None) skip = 1;
        else {
            int alive = 0;
            if (ri_team_alive(t, &alive) < 0) { Py_DECREF(t); Py_DECREF(kind); goto done; }
            if (!alive) skip = 1;
        }
        if (skip) { Py_DECREF(t); continue; }
        long long total = (long long)ceil((acc[a].mf + acc[a].kf) - 1e-9);
        if (total <= 0) { Py_DECREF(t); continue; }
        PyObject *prod = PyFloat_FromDouble((double)total * 0.75);
        if (!prod) { Py_DECREF(t); Py_DECREF(kind); goto done; }
        PyObject *rnd = PyObject_CallOneArg(rfn, prod);
        Py_DECREF(prod);
        if (!rnd) { Py_DECREF(t); Py_DECREF(kind); goto done; }
        long long rv = 0;
        int rr = obj_to_ll(rnd, &rv);
        Py_DECREF(rnd);
        if (rr < 0) { Py_DECREF(t); Py_DECREF(kind); goto done; }
        long long m_int = total < rv ? total : rv;
        long long k_int = total - m_int;
        PyObject *ctx2 = ri_make_ctx(game, src, caster, kind, t);
        if (!ctx2) { Py_DECREF(t); Py_DECREF(kind); goto done; }
        int ar = ri_apply_ll(game, ctx2, t, m_int, 0, k_int, 0);
        Py_DECREF(ctx2); Py_DECREF(t);
        if (ar < 0) { Py_DECREF(kind); goto done; }
    }
    Py_DECREF(kind);
    rc = 0;
done:
    free(acc);
    Py_DECREF(rng);
    return rc;
}

static int
ri_b_rin_ult(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)tgt; (void)key; (void)data; (void)duration;
    PyObject *ctargets = PyObject_GetAttrString(ctx, "targets");
    PyObject *t1 = NULL;
    if (!ctargets) return -1;
    if (PySequence_Length(ctargets) > 0) {
        t1 = PySequence_GetItem(ctargets, 0);
        if (!t1) { Py_DECREF(ctargets); return -1; }
    }
    Py_DECREF(ctargets);
    PyObject *ultk = ri_kind("ult");
    int rc = -1;
    if (t1 && t1 != Py_None) {
        int alive = 0;
        if (ri_team_alive(t1, &alive) < 0) { Py_DECREF(t1); return -1; }
        if (alive) {
            PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t1);
            if (!ctx2) { Py_DECREF(t1); return -1; }
            int ar = ri_apply_ll(game, ctx2, t1, 0, 4, 1, 0);
            Py_DECREF(ctx2);
            if (ar < 0) { Py_DECREF(t1); return -1; }
        }
    }
    PyObject *enemies = alive_enemies_impl(game, src);
    if (!enemies) { Py_XDECREF(t1); return -1; }
    Py_ssize_t en = PyList_GET_SIZE(enemies);
    for (Py_ssize_t i = 0; i < en; i++) {
        PyObject *t = PyList_GET_ITEM(enemies, i);
        if (t1 && t == t1) continue;
        int alive = 0;
        if (ri_team_alive(t, &alive) < 0) goto done;
        if (!alive) continue;
        PyObject *ctx2 = ri_make_ctx(game, src, caster, ultk, t);
        if (!ctx2) goto done;
        int ar = ri_apply_ll(game, ctx2, t, 0, 0, 1, 0);
        Py_DECREF(ctx2);
        if (ar < 0) goto done;
    }
    rc = 0;
done:
    Py_XDECREF(t1);
    Py_DECREF(enemies);
    return rc;
}

static int
ri_b_gil_extra(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)tgt; (void)key; (void)data; (void)duration;
    PyObject *hand = PyObject_GetAttrString(src, "hand");
    if (!hand) return -1;
    int has_saber = 0;
    Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PyList_GET_ITEM(hand, i);
        PyObject *ck = PyObject_GetAttrString(c, "key");
        if (!ck) { Py_DECREF(hand); return -1; }
        if (PyUnicode_Check(ck) && PyUnicode_CompareWithASCIIString(ck, "saber") == 0) has_saber = 1;
        Py_DECREF(ck);
        if (has_saber) break;
    }
    Py_DECREF(hand);
    if (!has_saber) return 0;
    PyObject *ctargets = PyObject_GetAttrString(ctx, "targets");
    PyObject *kind = PyObject_GetAttrString(ctx, "kind");
    if (!ctargets || !kind) { Py_XDECREF(ctargets); Py_XDECREF(kind); return -1; }
    PyObject *snap = PySequence_List(ctargets);
    Py_DECREF(ctargets);
    if (!snap) { Py_DECREF(kind); return -1; }
    int rc = -1;
    Py_ssize_t n = PyList_GET_SIZE(snap);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PyList_GET_ITEM(snap, i);
        if (!t || t == Py_None) continue;
        int alive = 0;
        if (ri_team_alive(t, &alive) < 0) goto done;
        if (!alive) continue;
        PyObject *ctx2 = ri_make_ctx(game, src, caster, kind, t);
        if (!ctx2) goto done;
        PyObject *tnm = PyObject_GetAttrString(t, "name");
        PyObject *msg = tnm ? ri_fmt("  👑 Saber 在场：额外对 %S 造成 2+0+1", tnm) : NULL;
        Py_XDECREF(tnm);
        if (!msg) { Py_DECREF(ctx2); goto done; }
        int sr = ri_say_msg(game, msg);
        if (sr < 0) { Py_DECREF(ctx2); goto done; }
        int ar = ri_apply_ll(game, ctx2, t, 2, 0, 1, 0);
        Py_DECREF(ctx2);
        if (ar < 0) goto done;
    }
    rc = 0;
done:
    Py_DECREF(snap); Py_DECREF(kind);
    return rc;
}

static int
ri_b_team_energy(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)caster; (void)key; (void)duration;
    int alive = 0;
    if (ri_team_alive(tgt, &alive) < 0) return -1;
    if (!alive) return 0;
    PyObject *hand = PyObject_GetAttrString(tgt, "hand");
    PyObject *add_obj = PyNumber_Long(data);
    PyObject *name = PyObject_GetAttrString(tgt, "name");
    if (!hand || !add_obj || !name) {
        Py_XDECREF(hand); Py_XDECREF(add_obj); Py_XDECREF(name); return -1;
    }
    int rc = -1;
    Py_ssize_t hn = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    for (Py_ssize_t i = 0; i < hn; i++) {
        PyObject *c = PyList_GET_ITEM(hand, i);
        PyObject *mode = ri_call1(game, "energy_mode", c);
        if (!mode) goto done;
        int skip = 0;
        if (PyUnicode_Check(mode)) {
            if (PyUnicode_CompareWithASCIIString(mode, "none") == 0 ||
                PyUnicode_CompareWithASCIIString(mode, "charge") == 0) skip = 1;
        }
        Py_DECREF(mode);
        if (skip) continue;
        if (ri_energy_up(game, c, add_obj) < 0) goto done;
    }
    {
        PyObject *msg = ri_fmt("  🔋 %S 全队获得 %S 点能量", name, add_obj);
        if (!msg) goto done;
        rc = ri_say_msg(game, msg);
    }
done:
    Py_XDECREF(hand); Py_XDECREF(add_obj); Py_XDECREF(name);
    return rc;
}

static int
ri_b_unimpl(PyObject *game, PyObject *ctx, PyObject *src, PyObject *caster, PyObject *tgt, PyObject *key, PyObject *data, PyObject *duration)
{
    (void)ctx; (void)src; (void)caster; (void)tgt; (void)data; (void)duration;
    PyObject *msg = ri_fmt("  [未实现的即时效果 %S]", key);
    if (!msg) return -1;
    return ri_say_msg(game, msg);
}

typedef int (*ri_fn)(PyObject *, PyObject *, PyObject *, PyObject *, PyObject *, PyObject *, PyObject *, PyObject *);

static int
ri_run_instant(PyObject *game, PyObject *ctx, PyObject *key, PyObject *tgt, PyObject *data, PyObject *duration)
{
    if (!PyUnicode_Check(key)) {
        PyErr_SetString(PyExc_TypeError, "key must be str");
        return -1;
    }
    const char *k = PyUnicode_AsUTF8(key);
    if (!k) return -1;
    PyObject *src = PyObject_GetAttrString(ctx, "team");
    PyObject *caster = PyObject_GetAttrString(ctx, "caster");
    if (!src || !caster) { Py_XDECREF(src); Py_XDECREF(caster); return -1; }
    static const struct { const char *name; ri_fn fn; } table[] = {
        {"SHIELD", ri_b_shield}, {"SHIELD_TOPUP", ri_b_shield_topup}, {"CONSUME_SHIELD", ri_b_consume_shield},
        {"KILL", ri_b_kill}, {"PURGE_SELF", ri_b_purge_self}, {"RECLAIM", ri_b_reclaim},
        {"ENERGY_UP", ri_b_energy_up}, {"BS_DRAW5", ri_b_bs_draw5}, {"MUTATE", ri_b_mutate},
        {"REVEAL", ri_b_reveal}, {"FUGUE_OUT", ri_b_fugue_out}, {"TOPAZ_STEAL5", ri_b_topaz_steal5},
        {"JIAOQIU_DISCARD5", ri_b_jiaoqiu_discard5}, {"CLEANSE_HIT", ri_b_cleanse_hit},
        {"HAPPY_T_ULT", ri_b_happy_t_ult}, {"OMEN_ULT", ri_b_omen_ult}, {"CIPHER_ULT", ri_b_cipher_ult},
        {"SW999_ULT", ri_b_sw999_ult}, {"EVANESCIA_ULT", ri_b_evanescia_ult}, {"WELT_BOUNCE", ri_b_welt_bounce},
        {"BAILU_REVIVE", ri_b_bailu_revive}, {"DOCTOR_ULT", ri_b_doctor_ult}, {"SWORD_ULT", ri_b_sword_ult},
        {"GEM_BURST", ri_b_gem_burst}, {"RIN_BOUNCE", ri_b_rin_bounce}, {"RIN_ULT", ri_b_rin_ult},
        {"GIL_EXTRA", ri_b_gil_extra}, {"TEAM_ENERGY", ri_b_team_energy},
    };
    ri_fn fn = ri_b_unimpl;
    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        if (strcmp(k, table[i].name) == 0) { fn = table[i].fn; break; }
    }
    int rc = fn(game, ctx, src, caster, tgt, key, data, duration);
    Py_DECREF(src); Py_DECREF(caster);
    return rc;
}

static PyObject *
gm_run_instant(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    P11_BIND(5, "ctx", "key", "tgt", "data", "duration");
    for (int i = 0; i < 5; i++) P11_REQ(i, "run_instant");
    if (ri_run_instant(game, slots[0], slots[1], slots[2], slots[3], slots[4]) < 0) return NULL;
    Py_RETURN_NONE;
}

/* ---- Game.__init__ ---- */
static PyObject *
ri_model_class(const char *name)
{
    if (!ri_models_mod) {
        ri_models_mod = PyImport_ImportModule("engine.models");
        if (!ri_models_mod) return NULL;
    }
    return PyObject_GetAttrString(ri_models_mod, name);
}

static int
ri_set_attr_steal(PyObject *obj, const char *name, PyObject *val)
{
    if (!val) return -1;
    int rc = PyObject_SetAttrString(obj, name, val);
    Py_DECREF(val);
    return rc;
}

static PyObject *
gm_game_init(PyObject *game, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    static const char *names[11] = {"assets", "ui", "rng", "seed", "enemy_count", "hand_limit",
                                    "player_name", "deck_copies", "human_tids", "start_hand", "variant"};
    PyObject *slots[11] = {NULL};
    unsigned char filled[11] = {0};
    if (bind_args(kwnames, args, nargs, names, slots, filled, 11) < 0) return NULL;

    PyObject *assets_in = filled[0] ? slots[0] : Py_None;
    PyObject *ui_in = filled[1] ? slots[1] : Py_None;
    PyObject *rng_in = filled[2] ? slots[2] : Py_None;
    PyObject *seed_in = filled[3] ? slots[3] : Py_None;
    PyObject *player_name = filled[6] ? slots[6] : NULL;
    PyObject *human_in = filled[8] ? slots[8] : Py_None;
    PyObject *variant_in = filled[10] ? slots[10] : NULL;

    PyObject *assets = NULL, *rng = NULL, *ui = NULL, *variant = NULL;
    PyObject *seasons = NULL, *human = NULL;
    PyObject *mod_assets = NULL, *mod_ui = NULL, *mod_var = NULL, *mod_rand = NULL;
    PyObject *keys = NULL, *pool = NULL, *deck = NULL, *teams = NULL;
    PyObject *teams_cls = NULL, *shields_cls = NULL;
    int rc = -1;

    /* assets */
    int t = PyObject_IsTrue(assets_in);
    if (t < 0) goto done;
    if (t) {
        assets = Py_NewRef(assets_in);
    } else {
        mod_assets = PyImport_ImportModule("engine.assets");
        if (!mod_assets) goto done;
        PyObject *ga = PyObject_GetAttrString(mod_assets, "get_assets");
        if (!ga) goto done;
        assets = PyObject_CallNoArgs(ga);
        Py_DECREF(ga);
        if (!assets) goto done;
    }
    if (ri_set_attr_steal(game, "assets", Py_NewRef(assets)) < 0) goto done;

    /* rng */
    t = PyObject_IsTrue(rng_in);
    if (t < 0) goto done;
    if (t) {
        rng = Py_NewRef(rng_in);
    } else {
        mod_rand = PyImport_ImportModule("random");
        if (!mod_rand) goto done;
        PyObject *rc_cls = PyObject_GetAttrString(mod_rand, "Random");
        if (!rc_cls) goto done;
        if (seed_in != Py_None) rng = PyObject_CallOneArg(rc_cls, seed_in);
        else rng = PyObject_CallNoArgs(rc_cls);
        Py_DECREF(rc_cls);
        if (!rng) goto done;
    }
    if (ri_set_attr_steal(game, "rng", Py_NewRef(rng)) < 0) goto done;

    /* ui */
    t = PyObject_IsTrue(ui_in);
    if (t < 0) goto done;
    if (t) {
        ui = Py_NewRef(ui_in);
    } else {
        mod_ui = PyImport_ImportModule("engine.ui");
        if (!mod_ui) goto done;
        PyObject *sc = PyObject_GetAttrString(mod_ui, "SilentUI");
        if (!sc) goto done;
        ui = PyObject_CallOneArg(sc, rng);
        Py_DECREF(sc);
        if (!ui) goto done;
    }
    if (ri_set_attr_steal(game, "ui", Py_NewRef(ui)) < 0) goto done;

    /* variant */
    mod_var = PyImport_ImportModule("engine.variants");
    if (!mod_var) goto done;
    {
        PyObject *gv = PyObject_GetAttrString(mod_var, "get_variant");
        if (!gv) goto done;
        if (variant_in) variant = PyObject_CallOneArg(gv, variant_in);
        else {
            PyObject *defv = PyUnicode_FromString("standard");
            if (!defv) { Py_DECREF(gv); goto done; }
            variant = PyObject_CallOneArg(gv, defv);
            Py_DECREF(defv);
        }
        Py_DECREF(gv);
        if (!variant) goto done;
    }
    if (ri_set_attr_steal(game, "variant", Py_NewRef(variant)) < 0) goto done;

    /* hand_limit / start_hand */
    PyObject *hand_limit = NULL, *start_hand = NULL;
    if (filled[5] && slots[5] != Py_None) hand_limit = Py_NewRef(slots[5]);
    else {
        hand_limit = PyObject_GetAttrString(variant, "hand_limit");
        if (!hand_limit) goto done;
    }
    if (filled[9] && slots[9] != Py_None) start_hand = Py_NewRef(slots[9]);
    else {
        start_hand = PyObject_GetAttrString(variant, "start_hand");
        if (!start_hand) goto done;
    }
    if (PyObject_SetAttrString(game, "hand_limit", hand_limit) < 0) { Py_DECREF(hand_limit); Py_DECREF(start_hand); goto done; }
    if (PyObject_SetAttrString(game, "start_hand", start_hand) < 0) { Py_DECREF(hand_limit); Py_DECREF(start_hand); goto done; }
    Py_DECREF(hand_limit); Py_DECREF(start_hand);

    /* enemy_count = max(0, min(max_teams - 1, enemy_count)) */
    {
        long long ec = 3;
        if (filled[4]) { if (obj_to_ll(slots[4], &ec) < 0) goto done; }
        PyObject *mt_o = PyObject_GetAttrString(variant, "max_teams");
        if (!mt_o) goto done;
        long long mt = 0;
        int br = obj_to_ll(mt_o, &mt);
        Py_DECREF(mt_o);
        if (br < 0) goto done;
        long long cap = mt - 1;
        if (cap < 0) cap = 0;
        if (ec > cap) ec = cap;
        if (ec < 0) ec = 0;
        PyObject *eco = PyLong_FromLongLong(ec);
        if (ri_set_attr_steal(game, "enemy_count", eco) < 0) goto done;
        /* 保存 ec 到临时属性之外局部变量在下方还需用；改用变量 ec_keep */
        PyObject *ec_read = PyObject_GetAttrString(game, "enemy_count");
        if (!ec_read) goto done;
        Py_DECREF(ec_read);
        /* 另存到 long 变量 */
        /* 下面会重新读取 attr 获取 ec */
        goto continue_init_after_ec;
    }
continue_init_after_ec: ;

    /* 其他基础属性 */
    if (ri_set_attr_steal(game, "uid_counter", PyLong_FromLong(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "deck", PyList_New(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "discard_pile", PyList_New(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "teams", PyList_New(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "current_team", Py_NewRef(Py_None)) < 0) goto done;
    if (ri_set_attr_steal(game, "game_over", Py_NewRef(Py_False)) < 0) goto done;
    if (ri_set_attr_steal(game, "winner", Py_NewRef(Py_None)) < 0) goto done;
    if (ri_set_attr_steal(game, "duel", Py_NewRef(Py_None)) < 0) goto done;
    if (ri_set_attr_steal(game, "turn_serial", PyLong_FromLong(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "av_clock", PyFloat_FromDouble(0.0)) < 0) goto done;
    if (ri_set_attr_steal(game, "log", PyList_New(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "_extra_ready", PyList_New(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "_nested_stack", PyList_New(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "_nested_depth", PyLong_FromLong(0)) < 0) goto done;
    if (ri_set_attr_steal(game, "_draw_guard", PyLong_FromLong(0)) < 0) goto done;

    /* seasons */
    seasons = PyImport_ImportModule("engine.seasons");
    if (!seasons) goto done;
    {
        PyObject *sid = PyObject_GetAttrString(seasons, "SEASON_ID");
        if (ri_set_attr_steal(game, "season_id", sid) < 0) goto done;
        PyObject *gamble = PyObject_GetAttrString(variant, "gamble");
        if (!gamble) goto done;
        int gb = PyObject_IsTrue(gamble);
        Py_DECREF(gamble);
        if (gb < 0) goto done;
        if (gb) {
            PyObject *mech = PyObject_GetAttrString(seasons, "MECHANIC");
            if (ri_set_attr_steal(game, "season_mechanic", mech) < 0) goto done;
        } else {
            if (ri_set_attr_steal(game, "season_mechanic", Py_NewRef(Py_None)) < 0) goto done;
        }
    }
    if (ri_set_attr_steal(game, "controllers", PyDict_New()) < 0) goto done;
    if (ri_set_attr_steal(game, "turn_hooks", PyDict_New()) < 0) goto done;

    /* human_tids */
    if (human_in != Py_None) {
        human = PySet_New(human_in);
        if (!human) goto done;
    } else {
        human = PySet_New(NULL);
        if (!human) goto done;
        PyObject *z = PyLong_FromLong(0);
        if (!z || PySet_Add(human, z) < 0) { Py_XDECREF(z); goto done; }
        Py_DECREF(z);
    }
    if (ri_set_attr_steal(game, "human_tids", Py_NewRef(human)) < 0) goto done;

    /* 卡池 */
    keys = PyObject_GetAttrString(assets, "char_keys");
    if (!keys) goto done;
    pool = PyList_New(0);
    if (!pool) goto done;
    long long copies = 1;
    if (filled[7]) { if (obj_to_ll(slots[7], &copies) < 0) goto done; }
    if (copies < 1) copies = 1;
    Py_ssize_t kn = PySequence_Length(keys);
    if (kn < 0) goto done;
    for (long long cp = 0; cp < copies; cp++) {
        for (Py_ssize_t i = 0; i < kn; i++) {
            PyObject *k = PySequence_GetItem(keys, i);
            if (!k) goto done;
            PyObject *w = ri_call1(game, "deck_weight", k);
            if (!w) { Py_DECREF(k); goto done; }
            long long wi = 0;
            int br = obj_to_ll(w, &wi);
            Py_DECREF(w);
            if (br < 0) { Py_DECREF(k); goto done; }
            for (long long q = 0; q < wi; q++) {
                if (PyList_Append(pool, k) < 0) { Py_DECREF(k); goto done; }
            }
            Py_DECREF(k);
        }
    }
    {
        PyObject *sh = ri_call1(rng, "shuffle", pool);
        if (!sh) goto done;
        Py_DECREF(sh);
    }
    deck = PyList_New(0);
    if (!deck) goto done;
    Py_ssize_t pn = PyList_GET_SIZE(pool);
    for (Py_ssize_t i = 0; i < pn; i++) {
        PyObject *k = PyList_GET_ITEM(pool, i);
        PyObject *card = ri_call1(game, "_new_card", k);
        if (!card) goto done;
        int ap = PyList_Append(deck, card);
        Py_DECREF(card);
        if (ap < 0) goto done;
    }
    if (ri_set_attr_steal(game, "deck", Py_NewRef(deck)) < 0) goto done;

    /* 队伍 */
    teams_cls = ri_model_class("Team");
    shields_cls = ri_model_class("Shield");
    if (!teams_cls || !shields_cls) goto done;
    teams = PyList_New(0);
    if (!teams) goto done;
    long long ec2 = 0;
    { PyObject *eco = PyObject_GetAttrString(game, "enemy_count"); if (!eco) goto done;
      int br = obj_to_ll(eco, &ec2); Py_DECREF(eco); if (br < 0) goto done; }

    /* player team */
    {
        PyObject *kwd = PyDict_New();
        PyObject *tid = PyLong_FromLong(0);
        PyObject *isp = Py_NewRef(Py_True);
        PyObject *hl = PyObject_GetAttrString(game, "hand_limit");
        PyObject *pname = player_name ? Py_NewRef(player_name) : PyUnicode_FromString("你");
        if (!kwd || !tid || !hl || !pname) {
            Py_XDECREF(kwd); Py_XDECREF(tid); Py_XDECREF(hl); Py_XDECREF(pname); Py_DECREF(isp); goto done;
        }
        PyDict_SetItemString(kwd, "tid", tid);
        PyDict_SetItemString(kwd, "name", pname);
        PyDict_SetItemString(kwd, "is_player", isp);
        PyDict_SetItemString(kwd, "hand_limit", hl);
        Py_DECREF(tid); Py_DECREF(isp); Py_DECREF(hl); Py_DECREF(pname);
        PyObject *empty_args = PyTuple_New(0);
        if (!empty_args) { Py_DECREF(kwd); goto done; }
        PyObject *tm = PyObject_Call(teams_cls, empty_args, kwd);
        Py_DECREF(empty_args); Py_DECREF(kwd);
        if (!tm) goto done;
        int ap = PyList_Append(teams, tm);
        Py_DECREF(tm);
        if (ap < 0) goto done;
    }
    for (long long i = 0; i < ec2; i++) {
        PyObject *kwd = PyDict_New();
        PyObject *tid = PyLong_FromLongLong(i + 1);
        PyObject *idx = PyLong_FromLongLong(i + 1);
        PyObject *pname = idx ? ri_fmt("敌方%S", idx) : NULL;
        Py_XDECREF(idx);
        PyObject *isp = Py_NewRef(Py_False);
        PyObject *hl = PyObject_GetAttrString(game, "hand_limit");
        if (!kwd || !tid || !pname || !hl) {
            Py_XDECREF(kwd); Py_XDECREF(tid); Py_XDECREF(pname); Py_XDECREF(hl); Py_DECREF(isp); goto done;
        }
        PyDict_SetItemString(kwd, "tid", tid);
        PyDict_SetItemString(kwd, "name", pname);
        PyDict_SetItemString(kwd, "is_player", isp);
        PyDict_SetItemString(kwd, "hand_limit", hl);
        Py_DECREF(tid); Py_DECREF(pname); Py_DECREF(hl); Py_DECREF(isp);
        PyObject *empty_args = PyTuple_New(0);
        if (!empty_args) { Py_DECREF(kwd); goto done; }
        PyObject *tm = PyObject_Call(teams_cls, empty_args, kwd);
        Py_DECREF(empty_args); Py_DECREF(kwd);
        if (!tm) goto done;
        int ap = PyList_Append(teams, tm);
        Py_DECREF(tm);
        if (ap < 0) goto done;
    }
    if (ri_set_attr_steal(game, "teams", Py_NewRef(teams)) < 0) goto done;

    /* 起手与护盾 */
    {
        PyObject *init_sp = PyObject_GetAttrString(variant, "init_sp");
        PyObject *osh = PyObject_GetAttrString(variant, "opening_shield");
        PyObject *osht = PyObject_GetAttrString(variant, "opening_shield_turns");
        PyObject *sh = PyObject_GetAttrString(game, "start_hand");
        if (!init_sp || !osh || !osht || !sh) {
            Py_XDECREF(init_sp); Py_XDECREF(osh); Py_XDECREF(osht); Py_XDECREF(sh); goto done;
        }
        long long osv = 0;
        if (obj_to_ll(osh, &osv) < 0) { Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
        Py_ssize_t tn = PyList_GET_SIZE(teams);
        for (Py_ssize_t i = 0; i < tn; i++) {
            PyObject *tm = PyList_GET_ITEM(teams, i);
            PyObject *drawn = draw_cards_impl(game, tm, sh, 1);
            if (!drawn) { Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
            Py_DECREF(drawn);
            PyObject *av = ri_call0(tm, "action_value");
            if (!av) { Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
            int sr = PyObject_SetAttrString(tm, "av", av);
            Py_DECREF(av);
            if (sr < 0) { Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
            if (PyObject_SetAttrString(tm, "sp", init_sp) < 0) { Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
            if (osv > 0) {
                PyObject *kwd = PyDict_New();
                PyObject *zero = PyLong_FromLong(0);
                if (!kwd || !zero) { Py_XDECREF(kwd); Py_XDECREF(zero); Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
                PyDict_SetItemString(kwd, "amount", osh);
                PyDict_SetItemString(kwd, "source_uid", zero);
                PyDict_SetItemString(kwd, "turns_left", osht);
                Py_DECREF(zero);
                PyObject *empty_args = PyTuple_New(0);
                if (!empty_args) { Py_DECREF(kwd); Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
                PyObject *shield = PyObject_Call(shields_cls, empty_args, kwd);
                Py_DECREF(empty_args); Py_DECREF(kwd);
                if (!shield) { Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
                PyObject *shields = PyObject_GetAttrString(tm, "shields");
                if (!shields) { Py_DECREF(shield); Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
                int ap = PyList_Append(shields, shield);
                Py_DECREF(shields); Py_DECREF(shield);
                if (ap < 0) { Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh); goto done; }
            }
        }
        Py_DECREF(init_sp); Py_DECREF(osh); Py_DECREF(osht); Py_DECREF(sh);
    }
    rc = 0;
done:
    Py_XDECREF(assets); Py_XDECREF(rng); Py_XDECREF(ui); Py_XDECREF(variant);
    Py_XDECREF(seasons); Py_XDECREF(human);
    Py_XDECREF(mod_assets); Py_XDECREF(mod_ui); Py_XDECREF(mod_var); Py_XDECREF(mod_rand);
    Py_XDECREF(keys); Py_XDECREF(pool); Py_XDECREF(deck); Py_XDECREF(teams);
    Py_XDECREF(teams_cls); Py_XDECREF(shields_cls);
    if (rc < 0) return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef game_methoddefs[] = {
    {"energy_cap", (PyCFunction)(void(*)(void))gm_energy_cap, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"energy_mode", (PyCFunction)(void(*)(void))gm_energy_mode, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"ult_ready", (PyCFunction)(void(*)(void))gm_ult_ready, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"skill_options", (PyCFunction)(void(*)(void))gm_skill_options, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"basic_option", (PyCFunction)(void(*)(void))gm_basic_option, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"recast_options", (PyCFunction)(void(*)(void))gm_recast_options, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"trigger_passives", (PyCFunction)(void(*)(void))gm_trigger_passives, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_trigger_other_turn_start", (PyCFunction)(void(*)(void))gm_trigger_other_turn_start, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"alive_enemies", (PyCFunction)(void(*)(void))gm_alive_enemies, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"team_by_tid", (PyCFunction)(void(*)(void))gm_team_by_tid, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"taunt_source", (PyCFunction)(void(*)(void))gm_taunt_source, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"resolve_mask", (PyCFunction)(void(*)(void))gm_resolve_mask, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"on_team_gain_cards", (PyCFunction)(void(*)(void))gm_on_team_gain_cards, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"add_effect", (PyCFunction)(void(*)(void))gm_add_effect, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"hit_check", (PyCFunction)(void(*)(void))gm_hit_check, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"apply_packet", (PyCFunction)(void(*)(void))gm_apply_packet, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"draw_cards", (PyCFunction)(void(*)(void))gm_draw_cards, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_ensure_deck", (PyCFunction)(void(*)(void))gm__ensure_deck, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_discard_cards", (PyCFunction)(void(*)(void))gm__discard_cards, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_random_discard", (PyCFunction)(void(*)(void))gm__random_discard, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"on_team_lose_cards", (PyCFunction)(void(*)(void))gm_on_team_lose_cards, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"apply_aura", (PyCFunction)(void(*)(void))gm_apply_aura, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_absorb_shield", (PyCFunction)(void(*)(void))gm__absorb_shield, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"damage_bonus_pct", (PyCFunction)(void(*)(void))gm_damage_bonus_pct, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"run_impl", (PyCFunction)(void(*)(void))gm_run_impl, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"new_card", (PyCFunction)(void(*)(void))gm_new_card, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"say", (PyCFunction)(void(*)(void))gm_say, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"team_label", (PyCFunction)(void(*)(void))gm_team_label, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_card_has_passive", (PyCFunction)(void(*)(void))gm__card_has_passive, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_req_ok", (PyCFunction)(void(*)(void))gm__req_ok, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_card_by_uid", (PyCFunction)(void(*)(void))gm__card_by_uid, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_choose_from_hand", (PyCFunction)(void(*)(void))gm__choose_from_hand, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"choose_enemy_targets", (PyCFunction)(void(*)(void))gm_choose_enemy_targets, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"choose_any_targets", (PyCFunction)(void(*)(void))gm_choose_any_targets, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_alloc_total", (PyCFunction)(void(*)(void))gm__alloc_total, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_resolve_args", (PyCFunction)(void(*)(void))gm__resolve_args, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_consume_effect", (PyCFunction)(void(*)(void))gm__consume_effect, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"gain_strange_energy", (PyCFunction)(void(*)(void))gm_gain_strange_energy, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_use_strange_energy", (PyCFunction)(void(*)(void))gm__use_strange_energy, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_gamble_times", (PyCFunction)(void(*)(void))gm__gamble_times, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"deck_weight", (PyCFunction)(void(*)(void))gm_deck_weight, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_gain_energy", (PyCFunction)(void(*)(void))gm__gain_energy, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"current_round", (PyCFunction)(void(*)(void))gm_current_round, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_handle_death", (PyCFunction)(void(*)(void))gm__handle_death, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_gilgamesh_on_death", (PyCFunction)(void(*)(void))gm__gilgamesh_on_death, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_try_bailu_revive", (PyCFunction)(void(*)(void))gm__try_bailu_revive, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_check_game_over", (PyCFunction)(void(*)(void))gm__check_game_over, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_mutate_hand", (PyCFunction)(void(*)(void))gm__mutate_hand, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"grant_extra_turn", (PyCFunction)(void(*)(void))gm_grant_extra_turn, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_save_turn_state", (PyCFunction)(void(*)(void))gm__save_turn_state, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_restore_turn_state", (PyCFunction)(void(*)(void))gm__restore_turn_state, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_begin_nested_extra_turn", (PyCFunction)(void(*)(void))gm__begin_nested_extra_turn, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_end_nested_extra_turn", (PyCFunction)(void(*)(void))gm__end_nested_extra_turn, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_run_nested_extra_turn", (PyCFunction)(void(*)(void))gm__run_nested_extra_turn, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"finish_nested_extra_turn", (PyCFunction)(void(*)(void))gm_finish_nested_extra_turn, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_form_tier", (PyCFunction)(void(*)(void))gm__form_tier, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_tick_turn_start_effects", (PyCFunction)(void(*)(void))gm__tick_turn_start_effects, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_auto_skills", (PyCFunction)(void(*)(void))gm__auto_skills, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"clear_effects_on", (PyCFunction)(void(*)(void))gm_clear_effects_on, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"do_basic", (PyCFunction)(void(*)(void))gm_do_basic, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"do_skill", (PyCFunction)(void(*)(void))gm_do_skill, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"do_ult", (PyCFunction)(void(*)(void))gm_do_ult, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"end_turn", (PyCFunction)(void(*)(void))gm_end_turn, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_advance_time", (PyCFunction)(void(*)(void))gm__advance_time, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_expire_av_effect", (PyCFunction)(void(*)(void))gm__expire_av_effect, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_next_actor", (PyCFunction)(void(*)(void))gm__next_actor, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"play", (PyCFunction)(void(*)(void))gm_play, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"take_turn", (PyCFunction)(void(*)(void))gm_take_turn, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"_after_turn", (PyCFunction)(void(*)(void))gm__after_turn, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"game_init", (PyCFunction)(void(*)(void))gm_game_init, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"run_instant", (PyCFunction)(void(*)(void))gm_run_instant, METH_FASTCALL | METH_KEYWORDS, NULL},
    {"status_lines", (PyCFunction)(void(*)(void))gm_status_lines, METH_FASTCALL | METH_KEYWORDS, NULL},
    {NULL, NULL, 0, NULL}};

static PyTypeObject GameMixin = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_fastclone.GameMixin",
    .tp_basicsize = sizeof(PyObject),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_methods = game_methoddefs,
};

/* =====================================================================
 * 第十四部分：ai/features.py 特征提取 C 版
 *   - state_vec / encode_hand / action_vec / encode_full / collate_actions
 *   - 返回 bytearray，由 Python 侧 np.frombuffer 零拷贝包成 numpy 数组
 * ===================================================================== */
static PyObject *g_feat_empty_dict = NULL;
static int team_get_alive(PyObject *team);

static PyObject *
feat_empty_dict(void)
{
    if (!g_feat_empty_dict) {
        g_feat_empty_dict = PyDict_New();
    }
    return g_feat_empty_dict;
}

static int
feat_get_long(PyObject *o, PyObject *k, long *out)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    long x = PyLong_AsLong(v);
    Py_DECREF(v);
    if (x == -1 && PyErr_Occurred()) return -1;
    *out = x;
    return 0;
}

static int
feat_get_double(PyObject *o, PyObject *k, double *out)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    double x = PyFloat_AsDouble(v);
    Py_DECREF(v);
    if (x == -1.0 && PyErr_Occurred()) return -1;
    *out = x;
    return 0;
}

static int
feat_get_bool(PyObject *o, PyObject *k, int *out)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    int x = PyObject_IsTrue(v);
    Py_DECREF(v);
    if (x < 0) return -1;
    *out = x;
    return 0;
}

static int
feat_list_len(PyObject *o, PyObject *k, Py_ssize_t *out)
{
    PyObject *v = g(o, k);
    if (!v) return -1;
    Py_ssize_t n = PyList_Check(v) ? PyList_GET_SIZE(v) : PySequence_Size(v);
    Py_DECREF(v);
    if (n < 0) return -1;
    *out = n;
    return 0;
}

static int
feat_u_eq(PyObject *a, PyObject *b, int *out)
{
    int r;
    if (a == b) r = 1;
    else if (PyUnicode_Check(a) && PyUnicode_Check(b)) r = (PyUnicode_Compare(a, b) == 0);
    else r = PyObject_RichCompareBool(a, b, Py_EQ);
    if (r < 0) return -1;
    *out = r;
    return 0;
}

static int
feat_cstr_eq(PyObject *a, const char *s, int *out)
{
    if (!PyUnicode_Check(a)) { *out = 0; return 0; }
    int r = PyUnicode_CompareWithASCIIString(a, s);
    if (r == -1 && PyErr_Occurred()) return -1;
    *out = (r == 0);
    return 0;
}

static PyObject *
feat_kit_of(PyObject *assets, PyObject *card)
{
    /* 等价 FeatureSpec: self.assets.kit(card.key)，找不到返回 None */
    if (!assets || assets == Py_None || !card || card == Py_None) Py_RETURN_NONE;
    PyObject *kits = g(assets, s_kits_k);
    if (!kits) return NULL;
    PyObject *ck = g(card, k_key);
    if (!ck) { Py_DECREF(kits); return NULL; }
    PyObject *kit = PyDict_GetItemWithError(kits, ck);
    Py_DECREF(ck);
    Py_DECREF(kits);
    if (!kit) {
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NONE;
    }
    return Py_NewRef(kit);
}

static int
feat_energy_cap(PyObject *game, PyObject *card, long *out)
{
    return energy_cap_impl(game, card, out);
}

/* info tuple:
 * (max_teams, blind, team_dim, global_dim, state_dim, char_index, effect_index, assets, act_dim)
 */
static int
feat_info_longs(PyObject *info, long *max_teams, int *blind, long *team_dim,
                long *global_dim, long *state_dim, long *act_dim)
{
    if (!PyTuple_Check(info) || PyTuple_GET_SIZE(info) < 9) {
        PyErr_SetString(PyExc_TypeError, "feature info tuple too short");
        return -1;
    }
    *max_teams = PyLong_AsLong(PyTuple_GET_ITEM(info, 0));
    if (*max_teams == -1 && PyErr_Occurred()) return -1;
    *blind = PyObject_IsTrue(PyTuple_GET_ITEM(info, 1));
    if (*blind < 0) return -1;
    *team_dim = PyLong_AsLong(PyTuple_GET_ITEM(info, 2));
    if (*team_dim == -1 && PyErr_Occurred()) return -1;
    *global_dim = PyLong_AsLong(PyTuple_GET_ITEM(info, 3));
    if (*global_dim == -1 && PyErr_Occurred()) return -1;
    *state_dim = PyLong_AsLong(PyTuple_GET_ITEM(info, 4));
    if (*state_dim == -1 && PyErr_Occurred()) return -1;
    *act_dim = PyLong_AsLong(PyTuple_GET_ITEM(info, 8));
    if (*act_dim == -1 && PyErr_Occurred()) return -1;
    return 0;
}

static int
feat_find_team_tid(PyObject *game, long tid, PyObject **out)
{
    PyObject *teams = g(game, k_teams);
    if (!teams) return -1;
    Py_ssize_t n = PyList_Check(teams) ? PyList_GET_SIZE(teams) : 0;
    PyObject *me = NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PyList_GET_ITEM(teams, i);
        long tv = 0;
        if (feat_get_long(t, k_tid, &tv) < 0) { Py_DECREF(teams); return -1; }
        if (tv == tid) { me = t; break; }
    }
    Py_DECREF(teams);
    if (!me) {
        PyErr_SetString(PyExc_KeyError, "team tid not found");
        return -1;
    }
    *out = Py_NewRef(me);
    return 0;
}

static int
feat_team_shield_total(PyObject *team, long *out)
{
    return team_shield_total_impl(team, out);
}

static int
feat_effect_sum_keys(PyObject *team, const char * const *keys, int nkeys, long *out)
{
    PyObject *effs = g(team, k_effects);
    if (!effs) return -1;
    long sum = 0;
    Py_ssize_t n = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *k = g(e, k_key);
        if (!k) { Py_DECREF(effs); return -1; }
        int hit = 0;
        for (int j = 0; j < nkeys; j++) {
            int eq = 0;
            if (feat_cstr_eq(k, keys[j], &eq) < 0) { Py_DECREF(k); Py_DECREF(effs); return -1; }
            if (eq) { hit = 1; break; }
        }
        Py_DECREF(k);
        if (hit) {
            PyObject *d = g(e, k_data);
            if (!d) { Py_DECREF(effs); return -1; }
            long dv = PyLong_AsLong(d);
            Py_DECREF(d);
            if (dv == -1 && PyErr_Occurred()) { Py_DECREF(effs); return -1; }
            sum += dv;
        }
    }
    Py_DECREF(effs);
    *out = sum;
    return 0;
}

static int
feat_fill_team_slot(PyObject *info, PyObject *game, PyObject *team, int is_me,
                    float *v, long max_teams, int blind, long team_dim)
{
    (void)max_teams;
    PyObject *assets = PyTuple_GET_ITEM(info, 7);
    PyObject *hand = g(team, k_hand);
    if (!hand) return -1;
    Py_ssize_t nh = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;

    int has_lock5 = 0;
    if (team_has_eff_key(team, s_LOCK5, &has_lock5) < 0) { Py_DECREF(hand); return -1; }

    long kit_skills = 0, ults_ready = 0, n5 = 0;
    double max_energy = 0.0, energy_sum = 0.0;

    for (Py_ssize_t i = 0; i < nh; i++) {
        PyObject *c = PyList_GET_ITEM(hand, i);
        long stars = 0, cap_long = 0;
        double energy = 0.0;
        if (feat_get_long(c, k_stars, &stars) < 0 ||
            feat_energy_cap(game, c, &cap_long) < 0 ||
            feat_get_double(c, k_energy, &energy) < 0) {
            Py_DECREF(hand);
            return -1;
        }
        double cap = (double)cap_long;
        if (cap < 1.0) cap = 1.0;
        double r = energy / cap;
        if (r > max_energy) max_energy = r;
        energy_sum += r;
        if (stars >= 5) n5 += 1;

        PyObject *kit = feat_kit_of(assets, c);
        if (!kit) { Py_DECREF(hand); return -1; }
        int has_sk = 0;
        if (kit != Py_None && PyDict_Check(kit)) {
            PyObject *skills = PyDict_GetItemWithError(kit, s_skills);
            if (!skills && PyErr_Occurred()) { Py_DECREF(kit); Py_DECREF(hand); return -1; }
            if (skills) {
                int tr = PyObject_IsTrue(skills);
                if (tr < 0) { Py_DECREF(kit); Py_DECREF(hand); return -1; }
                has_sk = tr;
            }
        }
        Py_DECREF(kit);
        if (has_sk && !(has_lock5 && stars >= 5)) kit_skills += 1;

        int ur = 0;
        if (ult_ready_impl(game, team, c, &ur) < 0) { Py_DECREF(hand); return -1; }
        if (ur) ults_ready += 1;
    }

    long alive = team_get_alive(team);
    if (alive < 0) { Py_DECREF(hand); return -1; }
    long shield = 0;
    if (feat_team_shield_total(team, &shield) < 0) { Py_DECREF(hand); return -1; }
    long sp = 0, speed = 0;
    double av = 0.0;
    if (feat_get_long(team, k_sp, &sp) < 0 ||
        feat_get_double(team, k_av, &av) < 0 ||
        team_speed_long(team, &speed) < 0) {
        Py_DECREF(hand);
        return -1;
    }
    PyObject *effs = g(team, k_effects);
    if (!effs) { Py_DECREF(hand); return -1; }
    Py_ssize_t neff = PyList_Check(effs) ? PyList_GET_SIZE(effs) : 0;

    v[0] = 1.0f;
    v[1] = is_me ? 1.0f : 0.0f;
    v[2] = alive ? 1.0f : 0.0f;
    v[3] = (float)((double)(nh < 20 ? nh : 20) / 20.0);
    double shv = (double)shield;
    if (shv > 60.0) shv = 60.0;
    v[4] = (float)(shv / 30.0);
    v[5] = (float)((double)sp / 5.0);
    double avv = av > 60.0 ? 60.0 : av;
    v[6] = (float)(avv / 20.0);
    v[7] = (float)((double)speed / 18.0);
    v[8] = (float)((double)(neff < 12 ? neff : 12) / 10.0);
    v[9] = (float)((double)n5 / 10.0);
    v[10] = (float)max_energy;
    double es2 = energy_sum / 2.0;
    if (es2 > 3.0) es2 = 3.0;
    v[11] = (float)es2;
    v[12] = (float)((double)(ults_ready < 5 ? ults_ready : 5) / 5.0);
    if (blind && !is_me) {
        v[7] = v[9] = v[10] = v[11] = v[12] = 0.0f;
    }

    PyObject *effect_index = PyTuple_GET_ITEM(info, 6);
    for (Py_ssize_t i = 0; i < neff; i++) {
        PyObject *e = PyList_GET_ITEM(effs, i);
        PyObject *ek = g(e, k_key);
        if (!ek) { Py_DECREF(effs); Py_DECREF(hand); return -1; }
        PyObject *idxo = PyDict_GetItemWithError(effect_index, ek);
        Py_DECREF(ek);
        if (!idxo && PyErr_Occurred()) { Py_DECREF(effs); Py_DECREF(hand); return -1; }
        if (idxo) {
            long idx = PyLong_AsLong(idxo);
            if (idx == -1 && PyErr_Occurred()) { Py_DECREF(effs); Py_DECREF(hand); return -1; }
            if (idx >= 0 && 13 + idx < team_dim) {
                double dv = 0.0;
                if (feat_get_double(e, k_data, &dv) < 0) { Py_DECREF(effs); Py_DECREF(hand); return -1; }
                if (dv > 100.0) dv = 100.0;
                double add = dv / 50.0;
                double cur = (double)v[13 + idx];
                v[13 + idx] = (float)(cur + add);
            }
        }
    }
    Py_DECREF(effs);
    Py_DECREF(hand);
    return 0;
}

/* team alive helper: returns 1/0/-1 on error */
static int
team_get_alive(PyObject *team)
{
    PyObject *a = g(team, k_alive);
    if (!a) return -1;
    int r = PyObject_IsTrue(a);
    Py_DECREF(a);
    return r;
}

static int
feat_fill_state(PyObject *game, PyObject *info, PyObject *me, long me_tid,
                int is_extra, float *out)
{
    long max_teams, team_dim, global_dim, state_dim, act_dim;
    int blind;
    if (feat_info_longs(info, &max_teams, &blind, &team_dim, &global_dim, &state_dim, &act_dim) < 0)
        return -1;
    memset(out, 0, (size_t)state_dim * sizeof(float));

    /* 第 0 槽 = 自己 */
    if (feat_fill_team_slot(info, game, me, 1, out, max_teams, blind, team_dim) < 0)
        return -1;

    PyObject *teams = g(game, k_teams);
    if (!teams) return -1;
    Py_ssize_t nt = PyList_Check(teams) ? PyList_GET_SIZE(teams) : 0;
    long slot = 1;
    long alive_cnt = 0;
    long total_hands = 0;
    for (Py_ssize_t i = 0; i < nt; i++) {
        PyObject *t = PyList_GET_ITEM(teams, i);
        long tid = 0;
        if (feat_get_long(t, k_tid, &tid) < 0) { Py_DECREF(teams); return -1; }
        int al = team_get_alive(t);
        if (al < 0) { Py_DECREF(teams); return -1; }
        PyObject *th = g(t, k_hand);
        if (!th) { Py_DECREF(teams); return -1; }
        long hn = PyList_Check(th) ? (long)PyList_GET_SIZE(th) : 0;
        Py_DECREF(th);
        if (al) { alive_cnt++; total_hands += hn; }
        if (tid == me_tid) continue;
        if (slot < max_teams) {
            float *dst = out + slot * team_dim;
            if (feat_fill_team_slot(info, game, t, 0, dst, max_teams, blind, team_dim) < 0) {
                Py_DECREF(teams);
                return -1;
            }
            slot++;
        }
    }
    Py_DECREF(teams);

    long g0 = max_teams * team_dim;
    if (g0 + 8 > state_dim) {
        PyErr_SetString(PyExc_ValueError, "state_dim too small for global features");
        return -1;
    }
    long turn_index = 0;
    if (feat_get_long(me, k_turn_index, &turn_index) < 0) return -1;
    PyObject *deck = g(game, k_deck);
    PyObject *disc = g(game, k_discard_pile);
    if (!deck || !disc) { Py_XDECREF(deck); Py_XDECREF(disc); return -1; }
    long ndeck = PyList_Check(deck) ? (long)PyList_GET_SIZE(deck) : 0;
    long ndisc = PyList_Check(disc) ? (long)PyList_GET_SIZE(disc) : 0;
    Py_DECREF(deck); Py_DECREF(disc);

    PyObject *teams2 = g(game, k_teams);
    long nt2 = teams2 && PyList_Check(teams2) ? (long)PyList_GET_SIZE(teams2) : 0;
    Py_XDECREF(teams2);
    double denom = (max_teams == 6) ? 6.0 : (double)max_teams;
    double hand_denom = (max_teams == 6) ? 60.0 : 10.0 * (double)max_teams;

    out[g0 + 0] = (float)((double)(turn_index < 20 ? turn_index : 20) / 10.0);
    out[g0 + 1] = (float)((double)(ndeck < 150 ? ndeck : 150) / 100.0);
    out[g0 + 2] = (float)((double)(ndisc < 200 ? ndisc : 200) / 100.0);
    out[g0 + 3] = (float)((double)nt2 / denom);
    out[g0 + 4] = (float)((double)alive_cnt / denom);
    out[g0 + 5] = is_extra ? 1.0f : 0.0f;
    double hr = (double)total_hands / hand_denom;
    if (hr > 1.0) hr = 1.0;
    out[g0 + 6] = (float)hr;

    int duel_flag = 0;
    PyObject *duel = g(game, k_duel);
    if (!duel) return -1;
    if (duel != Py_None) {
        int tr = PyObject_IsTrue(duel);
        if (tr < 0) { Py_DECREF(duel); return -1; }
        if (tr && PyDict_Check(duel)) {
            PyObject *da = PyDict_GetItemWithError(duel, s_duel_a);
            PyObject *db = da ? PyDict_GetItemWithError(duel, s_duel_b) : NULL;
            if (!da && PyErr_Occurred()) { Py_DECREF(duel); return -1; }
            if (!db && PyErr_Occurred()) { Py_DECREF(duel); return -1; }
            if (da && db) {
                PyObject *me_tid_obj = PyLong_FromLong(me_tid);
                if (!me_tid_obj) { Py_DECREF(duel); return -1; }
                int e1 = (da == me_tid_obj) ? 1 : PyObject_RichCompareBool(da, me_tid_obj, Py_EQ);
                int e2 = (db == me_tid_obj) ? 1 : PyObject_RichCompareBool(db, me_tid_obj, Py_EQ);
                Py_DECREF(me_tid_obj);
                if (e1 < 0 || e2 < 0) { Py_DECREF(duel); return -1; }
                duel_flag = (e1 || e2);
            }
        }
    }
    Py_DECREF(duel);
    out[g0 + 7] = duel_flag ? 1.0f : 0.0f;
    return 0;
}

static int
feat_skill_has_any(PyObject *skills)
{
    /* any(sd.get("kind") in ("skill","enhanced_skill") for sd in skills.values()) */
    if (!skills || !PyDict_Check(skills)) return 0;
    Py_ssize_t pos = 0;
    PyObject *k, *v;
    while (PyDict_Next(skills, &pos, &k, &v)) {
        if (!v || !PyDict_Check(v)) continue;
        PyObject *kind = PyDict_GetItemWithError(v, s_kind);
        if (!kind) {
            if (PyErr_Occurred()) return -1;
            continue;
        }
        int eq1 = 0, eq2 = 0;
        if (feat_u_eq(kind, s_skill, &eq1) < 0) return -1;
        if (eq1) return 1;
        if (feat_u_eq(kind, s_enhanced_skill, &eq2) < 0) return -1;
        if (eq2) return 1;
    }
    return 0;
}

static int
feat_fill_hand(PyObject *game, PyObject *info, PyObject *team,
               long long *ids, float *feats)
{
    for (int i = 0; i < 20; i++) ids[i] = 0;
    memset(feats, 0, (size_t)(20 * 12) * sizeof(float));
    PyObject *assets = PyTuple_GET_ITEM(info, 7);
    PyObject *char_index = PyTuple_GET_ITEM(info, 5);
    PyObject *hand = g(team, k_hand);
    if (!hand) return -1;
    Py_ssize_t nh = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    int has_lock5 = 0;
    if (team_has_eff_key(team, s_LOCK5, &has_lock5) < 0) { Py_DECREF(hand); return -1; }

    Py_ssize_t lim = nh < 20 ? nh : 20;
    for (Py_ssize_t i = 0; i < lim; i++) {
        PyObject *c = PyList_GET_ITEM(hand, i);
        long stars = 0, basic_used = 0, skill_used = 0, extra_basic = 0;
        long cap_long = 0, speed = 0;
        double energy = 0.0;
        if (feat_get_long(c, k_stars, &stars) < 0 ||
            feat_get_double(c, k_energy, &energy) < 0 ||
            feat_get_long(c, k_basic_used, &basic_used) < 0 ||
            feat_get_long(c, k_skill_used, &skill_used) < 0 ||
            feat_get_long(c, k_extra_basic, &extra_basic) < 0 ||
            feat_energy_cap(game, c, &cap_long) < 0 ||
            card_speed_long(c, &speed) < 0) {
            Py_DECREF(hand);
            return -1;
        }
        int locked5 = (has_lock5 && stars >= 5);
        PyObject *ck = g(c, k_key);
        if (!ck) { Py_DECREF(hand); return -1; }
        PyObject *ci = PyDict_GetItemWithError(char_index, ck);
        if (!ci && PyErr_Occurred()) { Py_DECREF(ck); Py_DECREF(hand); return -1; }
        long cidx = 0;
        if (ci) {
            cidx = PyLong_AsLong(ci);
            if (cidx == -1 && PyErr_Occurred()) { Py_DECREF(ck); Py_DECREF(hand); return -1; }
        }
        ids[i] = (long long)cidx;

        PyObject *kit = feat_kit_of(assets, c);
        if (!kit) { Py_DECREF(ck); Py_DECREF(hand); return -1; }
        int has_skill = 0;
        if (kit != Py_None && PyDict_Check(kit)) {
            PyObject *skills = PyDict_GetItemWithError(kit, s_skills);
            if (!skills && PyErr_Occurred()) { Py_DECREF(kit); Py_DECREF(ck); Py_DECREF(hand); return -1; }
            has_skill = feat_skill_has_any(skills);
            if (has_skill < 0) { Py_DECREF(kit); Py_DECREF(ck); Py_DECREF(hand); return -1; }
        }
        Py_DECREF(kit);
        Py_DECREF(ck);

        PyObject *bo = basic_option_impl(game, team, c);
        if (!bo) { Py_DECREF(hand); return -1; }
        int can_basic = (bo != Py_None);
        Py_DECREF(bo);
        int can_skill = 0;
        if (!locked5) {
            PyObject *so = skill_options_impl(game, team, c, 0);
            if (!so) { Py_DECREF(hand); return -1; }
            can_skill = (PyList_Check(so) ? PyList_GET_SIZE(so) : PySequence_Size(so)) > 0;
            Py_DECREF(so);
        }
        int ur = 0;
        if (ult_ready_impl(game, team, c, &ur) < 0) { Py_DECREF(hand); return -1; }

        double cap_raw = (double)cap_long;
        double cap = cap_raw;
        if (cap < 1.0) cap = 1.0;
        double er = energy / cap;
        if (er > 1.0) er = 1.0;
        double extra_r = (double)extra_basic / 3.0;
        if (extra_r > 1.0) extra_r = 1.0;
        double cap_r = cap_raw / 500.0;
        if (cap_r > 1.0) cap_r = 1.0;
        double f1 = (double)stars / 5.0;
        double f3 = (double)speed / 18.0;
        long sk_capped = skill_used < 3 ? skill_used : 3;
        double f5 = (double)sk_capped / 3.0;
        float *f = feats + i * 12;
        f[0] = 1.0f;
        f[1] = (float)f1;
        f[2] = (float)er;
        f[3] = (float)f3;
        f[4] = basic_used > 0 ? 1.0f : 0.0f;
        f[5] = (float)f5;
        f[6] = can_basic ? 1.0f : 0.0f;
        f[7] = (has_skill && can_skill) ? 1.0f : 0.0f;
        f[8] = ur ? 1.0f : 0.0f;
        f[9] = (float)extra_r;
        f[10] = (float)cap_r;
        f[11] = locked5 ? 1.0f : 0.0f;
    }
    Py_DECREF(hand);
    return 0;
}

static int
feat_sd_needs(PyObject *sd, long *out)
{
    if (!sd || !PyDict_Check(sd)) { *out = 0; return 0; }
    PyObject *v = PyDict_GetItemWithError(sd, s_needs);
    if (!v) {
        if (PyErr_Occurred()) return -1;
        *out = 0;
        return 0;
    }
    PyObject *lv = PyNumber_Long(v);
    if (!lv) return -1;
    long x = PyLong_AsLong(lv);
    Py_DECREF(lv);
    if (x == -1 && PyErr_Occurred()) return -1;
    *out = x;
    return 0;
}

static int
feat_fill_action(PyObject *game, PyObject *info, PyObject *team, PyObject *act,
                 float *v, long *char_out)
{
    long max_teams, team_dim, global_dim, state_dim, act_dim;
    int blind;
    if (feat_info_longs(info, &max_teams, &blind, &team_dim, &global_dim, &state_dim, &act_dim) < 0)
        return -1;
    memset(v, 0, (size_t)act_dim * sizeof(float));
    *char_out = 0;

    if (act == Py_None) {
        v[3] = 1.0f;
        return 0;
    }
    PyObject *kind = g(act, s_kind);
    if (!kind) return -1;
    int is_stop = 0, is_basic = 0, is_skill = 0, is_ult = 0;
    if (feat_cstr_eq(kind, "stop", &is_stop) < 0 ||
        feat_cstr_eq(kind, "basic", &is_basic) < 0 ||
        feat_cstr_eq(kind, "skill", &is_skill) < 0 ||
        feat_cstr_eq(kind, "ult", &is_ult) < 0) {
        Py_DECREF(kind);
        return -1;
    }
    if (is_stop) {
        Py_DECREF(kind);
        v[3] = 1.0f;
        return 0;
    }
    if (is_basic) v[0] = 1.0f;
    else if (is_skill) v[1] = 1.0f;
    else v[2] = 1.0f;

    PyObject *assets = PyTuple_GET_ITEM(info, 7);
    PyObject *char_index = PyTuple_GET_ITEM(info, 5);

    /* 找 card */
    PyObject *card = NULL;
    long act_uid = 0;
    if (feat_get_long(act, s_card_uid, &act_uid) < 0) { Py_DECREF(kind); return -1; }
    PyObject *hand = g(team, k_hand);
    if (!hand) { Py_DECREF(kind); return -1; }
    Py_ssize_t nh = PyList_Check(hand) ? PyList_GET_SIZE(hand) : 0;
    for (Py_ssize_t i = 0; i < nh; i++) {
        PyObject *c = PyList_GET_ITEM(hand, i);
        long cu = 0;
        if (feat_get_long(c, k_uid, &cu) < 0) { Py_DECREF(hand); Py_DECREF(kind); return -1; }
        if (cu == act_uid) { card = c; break; }
    }
    Py_DECREF(hand);

    PyObject *kit = NULL;
    if (card) {
        kit = feat_kit_of(assets, card);
        if (!kit) { Py_DECREF(kind); return -1; }
    }
    PyObject *empty = feat_empty_dict();
    if (!empty) { Py_XDECREF(kit); Py_DECREF(kind); return -1; }
    if (!kit) kit = Py_NewRef(empty);

    /* 选 sd：与 Python action_vec 的 if/elif/else 分支一致 */
    PyObject *sd_owned = NULL;
    PyObject *sd = NULL;
    if (is_basic) {
        PyObject *bo = NULL;
        int truth = 0;
        if (card) {
            bo = basic_option_impl(game, team, card);
            if (!bo) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
            if (bo != Py_None) {
                truth = PyObject_IsTrue(bo);
                if (truth < 0) { Py_DECREF(bo); Py_DECREF(kit); Py_DECREF(kind); return -1; }
            }
        }
        if (truth) {
            sd_owned = bo;
            sd = bo;
        } else {
            Py_XDECREF(bo);
            if (PyDict_Check(kit)) {
                PyObject *sk = PyDict_GetItemWithError(kit, s_skills);
                if (!sk && PyErr_Occurred()) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
                if (sk && PyDict_Check(sk)) {
                    PyObject *b = PyDict_GetItemWithError(sk, s_basic);
                    if (!b && PyErr_Occurred()) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
                    if (b) {
                        int bt = PyObject_IsTrue(b);
                        if (bt < 0) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
                        if (bt) sd = b;
                    }
                }
            }
            if (!sd) {
                PyObject *standard = g(assets, s_standard);
                if (!standard) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
                if (PyDict_Check(standard)) {
                    PyObject *b = PyDict_GetItemWithError(standard, s_basic);
                    if (!b && PyErr_Occurred()) { Py_DECREF(standard); Py_DECREF(kit); Py_DECREF(kind); return -1; }
                    if (b) {
                        int bt = PyObject_IsTrue(b);
                        if (bt < 0) { Py_DECREF(standard); Py_DECREF(kit); Py_DECREF(kind); return -1; }
                        if (bt) sd = b;
                    }
                }
                Py_DECREF(standard);
            }
        }
    } else if (is_skill) {
        PyObject *skills = NULL;
        if (kit != Py_None && PyDict_Check(kit)) {
            skills = PyDict_GetItemWithError(kit, s_skills);
            if (!skills && PyErr_Occurred()) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
        }
        if (skills && PyDict_Check(skills)) {
            PyObject *sn = g(act, s_skill_name);
            if (!sn) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
            if (PyUnicode_Check(sn)) sd = PyDict_GetItemWithError(skills, sn);
            if (!sd && PyErr_Occurred()) { Py_DECREF(sn); Py_DECREF(kit); Py_DECREF(kind); return -1; }
            Py_DECREF(sn);
        }
    } else {
        PyObject *skills = NULL;
        if (kit != Py_None && PyDict_Check(kit)) {
            skills = PyDict_GetItemWithError(kit, s_skills);
            if (!skills && PyErr_Occurred()) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
        }
        if (skills && PyDict_Check(skills)) {
            sd = PyDict_GetItemWithError(skills, s_ult);
            if (!sd && PyErr_Occurred()) { Py_DECREF(kit); Py_DECREF(kind); return -1; }
        }
    }
    if (!sd) sd = empty;
    if (!PyDict_Check(sd)) sd = empty;

    /* v[4] enhanced kind */
    PyObject *sdk = PyDict_GetItemWithError(sd, s_kind);
    if (!sdk && PyErr_Occurred()) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1; }
    if (sdk) {
        int e1 = 0, e2 = 0;
        if (feat_cstr_eq(sdk, "enhanced_basic", &e1) < 0 ||
            feat_cstr_eq(sdk, "enhanced_skill", &e2) < 0) {
            Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1;
        }
        if (e1 || e2) v[4] = 1.0f;
    }

    if (card) {
        long stars = 0, basic_used = 0, skill_used = 0, cap_long = 0, speed = 0;
        double energy = 0.0;
        if (feat_get_long(card, k_stars, &stars) < 0 ||
            feat_get_double(card, k_energy, &energy) < 0 ||
            feat_get_long(card, k_basic_used, &basic_used) < 0 ||
            feat_get_long(card, k_skill_used, &skill_used) < 0 ||
            feat_energy_cap(game, card, &cap_long) < 0 ||
            card_speed_long(card, &speed) < 0) {
            Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1;
        }
        double cap = (double)cap_long;
        if (cap < 1.0) cap = 1.0;
        PyObject *bo = basic_option_impl(game, team, card);
        if (!bo) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1; }
        int can_basic = (bo != Py_None);
        Py_DECREF(bo);
        long sk_capped = skill_used < 3 ? skill_used : 3;
        v[5] = (float)((double)stars / 5.0);
        v[6] = (float)(energy / cap);
        v[7] = (float)((double)speed / 18.0);
        v[8] = basic_used > 0 ? 1.0f : 0.0f;
        v[9] = (float)((double)sk_capped / 3.0);
        v[10] = can_basic ? 1.0f : 0.0f;
        v[11] = 1.0f;

        PyObject *ck = g(card, k_key);
        if (!ck) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1; }
        PyObject *ci = PyDict_GetItemWithError(char_index, ck);
        Py_DECREF(ck);
        if (!ci && PyErr_Occurred()) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1; }
        if (ci) {
            long idx = PyLong_AsLong(ci);
            if (idx == -1 && PyErr_Occurred()) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1; }
            *char_out = idx;
        }
    }

    long needs = 0;
    if (feat_sd_needs(sd, &needs) < 0) {
        Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1;
    }
    v[12] = (float)((double)needs / 3.0);

    PyObject *targets = g(act, s_targets);
    if (!targets) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1; }
    PyObject *tseq = PySequence_Fast(targets, "targets");
    Py_DECREF(targets);
    if (!tseq) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1; }
    Py_ssize_t tn = PySequence_Fast_GET_SIZE(tseq);
    PyObject *tg_stack[32];
    PyObject **tg = tg_stack;
    if (tn > 32) {
        tg = (PyObject **)PyMem_Malloc(sizeof(PyObject *) * (size_t)tn);
        if (!tg) { PyErr_NoMemory(); Py_DECREF(tseq); Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); return -1; }
    }
    Py_ssize_t ntg = 0;
    for (Py_ssize_t i = 0; i < tn; i++) {
        PyObject *t = team_by_tid_impl(game, PySequence_Fast_GET_ITEM(tseq, i));
        if (!t) goto act_fail_tg;
        if (t != Py_None) {
            int al = team_get_alive(t);
            if (al < 0) { Py_DECREF(t); goto act_fail_tg; }
            if (al) tg[ntg++] = t;
            else Py_DECREF(t);
        } else {
            Py_DECREF(t);
        }
    }

    v[13] = (float)((double)(ntg < 3 ? ntg : 3) / 3.0);
    if (ntg > 0) {
        long min_h = 0, max_h = 0, sum_h = 0, sum_sh = 0, le2 = 0, vuln = 0;
        int first = 1;
        static const char *vuln_keys[5] = {"VULN", "HYS_VULN", "FINALITY", "PEARL_MARK", "HAPPY_T"};
        for (Py_ssize_t i = 0; i < ntg; i++) {
            PyObject *t = tg[i];
            PyObject *th = g(t, k_hand);
            if (!th) goto act_fail_tg;
            long hn = PyList_Check(th) ? (long)PyList_GET_SIZE(th) : 0;
            Py_DECREF(th);
            if (first || hn < min_h) min_h = hn;
            if (first || hn > max_h) max_h = hn;
            first = 0;
            sum_h += hn;
            if (hn <= 2) le2++;
            long sh = 0;
            if (feat_team_shield_total(t, &sh) < 0) goto act_fail_tg;
            sum_sh += sh;
            long vv = 0;
            if (feat_effect_sum_keys(t, vuln_keys, 5, &vv) < 0) goto act_fail_tg;
            vuln += vv;
        }
        v[14] = (float)((double)(min_h < 20 ? min_h : 20) / 20.0);
        v[15] = (float)((double)(max_h < 20 ? max_h : 20) / 20.0);
        v[16] = (float)((double)(sum_h < 60 ? sum_h : 60) / 20.0);
        v[17] = (float)((double)(sum_sh < 60 ? sum_sh : 60) / 20.0);
        v[18] = (float)((double)(vuln < 300 ? vuln : 300) / 100.0);
        v[19] = (float)((double)le2 / 3.0);
    }

    /* sp_cost */
    if (!is_ult) {
        PyObject *cost = NULL;
        PyObject *cost_owned = NULL;
        if (PyDict_Check(sd)) {
            cost = PyDict_GetItemWithError(sd, s_sp_cost);
            if (!cost && PyErr_Occurred()) goto act_fail_tg;
        }
        if (!cost) {
            cost = m_one;
        } else if (PyList_Check(cost)) {
            PyObject *args = g(act, s_args);
            if (!args) goto act_fail_tg;
            int args_truth = PyObject_IsTrue(args);
            if (args_truth < 0) { Py_DECREF(args); goto act_fail_tg; }
            if (args_truth) {
                cost_owned = PySequence_GetItem(args, 0);
                Py_DECREF(args);
                if (!cost_owned) goto act_fail_tg;
                cost = cost_owned;
            } else {
                Py_DECREF(args);
                if (PyList_GET_SIZE(cost) == 0) {
                    PyErr_SetString(PyExc_IndexError, "list index out of range");
                    goto act_fail_tg;
                }
                cost = PyList_GET_ITEM(cost, 0);
            }
        }
        double cv = PyFloat_AsDouble(cost);
        Py_XDECREF(cost_owned);
        if (cv == -1.0 && PyErr_Occurred()) goto act_fail_tg;
        v[20] = (float)(cv / 5.0);
    } else {
        v[20] = 0.0f;
    }

    {
        PyObject *args = g(act, s_args);
        if (!args) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); goto act_cleanup_seq; }
        int atruth = PyObject_IsTrue(args);
        Py_DECREF(args);
        if (atruth < 0) { Py_XDECREF(sd_owned); Py_DECREF(kit); Py_DECREF(kind); goto act_cleanup_seq; }
        v[21] = atruth ? 1.0f : 0.0f;
    }

    for (Py_ssize_t i = 0; i < ntg; i++) Py_DECREF(tg[i]);
    if (tg != tg_stack) PyMem_Free(tg);
    Py_DECREF(tseq);
    Py_XDECREF(sd_owned);
    Py_DECREF(kit);
    Py_DECREF(kind);
    return 0;

act_fail_tg:
    for (Py_ssize_t i = 0; i < ntg; i++) Py_DECREF(tg[i]);
    if (tg != tg_stack) PyMem_Free(tg);
    Py_DECREF(tseq);
    Py_XDECREF(sd_owned);
    Py_DECREF(kit);
    Py_DECREF(kind);
    return -1;

act_cleanup_seq:
    for (Py_ssize_t i = 0; i < ntg; i++) Py_DECREF(tg[i]);
    if (tg != tg_stack) PyMem_Free(tg);
    Py_DECREF(tseq);
    return -1;

}

/* ---- Python 入口 ---- */

static PyObject *
fc_feature_state(PyObject *self, PyObject *args)
{
    PyObject *game, *info, *tid_obj;
    int is_extra = 0;
    if (!PyArg_ParseTuple(args, "OOO|p", &game, &info, &tid_obj, &is_extra)) return NULL;
    long max_teams, team_dim, global_dim, state_dim, act_dim;
    int blind;
    if (feat_info_longs(info, &max_teams, &blind, &team_dim, &global_dim, &state_dim, &act_dim) < 0) return NULL;
    long tid = PyLong_AsLong(tid_obj);
    if (tid == -1 && PyErr_Occurred()) return NULL;
    PyObject *me = NULL;
    if (feat_find_team_tid(game, tid, &me) < 0) return NULL;
    PyObject *buf = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)state_dim * 4);
    if (!buf) { Py_DECREF(me); return NULL; }
    memset(PyByteArray_AS_STRING(buf), 0, (size_t)state_dim * 4);
    int rc = feat_fill_state(game, info, me, tid, is_extra, (float *)PyByteArray_AS_STRING(buf));
    Py_DECREF(me);
    if (rc < 0) { Py_DECREF(buf); return NULL; }
    return buf;
}

static PyObject *
fc_feature_hand(PyObject *self, PyObject *args)
{
    PyObject *game, *info, *team;
    if (!PyArg_ParseTuple(args, "OOO", &game, &info, &team)) return NULL;
    PyObject *ibuf = PyByteArray_FromStringAndSize(NULL, 20 * (Py_ssize_t)sizeof(long long));
    PyObject *fbuf = PyByteArray_FromStringAndSize(NULL, 20 * 12 * (Py_ssize_t)sizeof(float));
    if (!ibuf || !fbuf) { Py_XDECREF(ibuf); Py_XDECREF(fbuf); return NULL; }
    memset(PyByteArray_AS_STRING(ibuf), 0, 20 * sizeof(long long));
    memset(PyByteArray_AS_STRING(fbuf), 0, 20 * 12 * sizeof(float));
    int rc = feat_fill_hand(game, info, team, (long long *)PyByteArray_AS_STRING(ibuf),
                            (float *)PyByteArray_AS_STRING(fbuf));
    if (rc < 0) { Py_DECREF(ibuf); Py_DECREF(fbuf); return NULL; }
    PyObject *ret = PyTuple_Pack(2, ibuf, fbuf);
    Py_DECREF(ibuf); Py_DECREF(fbuf);
    return ret;
}

static PyObject *
fc_feature_full(PyObject *self, PyObject *args)
{
    PyObject *game, *info, *tid_obj;
    int is_extra = 0;
    if (!PyArg_ParseTuple(args, "OOO|p", &game, &info, &tid_obj, &is_extra)) return NULL;
    long max_teams, team_dim, global_dim, state_dim, act_dim;
    int blind;
    if (feat_info_longs(info, &max_teams, &blind, &team_dim, &global_dim, &state_dim, &act_dim) < 0) return NULL;
    long tid = PyLong_AsLong(tid_obj);
    if (tid == -1 && PyErr_Occurred()) return NULL;
    PyObject *me = NULL;
    if (feat_find_team_tid(game, tid, &me) < 0) return NULL;

    PyObject *sbuf = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)state_dim * 4);
    PyObject *ibuf = PyByteArray_FromStringAndSize(NULL, 20 * (Py_ssize_t)sizeof(long long));
    PyObject *fbuf = PyByteArray_FromStringAndSize(NULL, 20 * 12 * (Py_ssize_t)sizeof(float));
    if (!sbuf || !ibuf || !fbuf) {
        Py_XDECREF(sbuf); Py_XDECREF(ibuf); Py_XDECREF(fbuf); Py_DECREF(me);
        return NULL;
    }
    memset(PyByteArray_AS_STRING(sbuf), 0, (size_t)state_dim * 4);
    memset(PyByteArray_AS_STRING(ibuf), 0, 20 * sizeof(long long));
    memset(PyByteArray_AS_STRING(fbuf), 0, 20 * 12 * sizeof(float));
    int rc = feat_fill_state(game, info, me, tid, is_extra, (float *)PyByteArray_AS_STRING(sbuf));
    if (rc == 0) {
        rc = feat_fill_hand(game, info, me, (long long *)PyByteArray_AS_STRING(ibuf),
                            (float *)PyByteArray_AS_STRING(fbuf));
    }
    Py_DECREF(me);
    if (rc < 0) { Py_DECREF(sbuf); Py_DECREF(ibuf); Py_DECREF(fbuf); return NULL; }
    PyObject *ret = PyTuple_Pack(3, sbuf, ibuf, fbuf);
    Py_DECREF(sbuf); Py_DECREF(ibuf); Py_DECREF(fbuf);
    return ret;
}

static PyObject *
fc_feature_action(PyObject *self, PyObject *args)
{
    PyObject *game, *info, *team, *act;
    if (!PyArg_ParseTuple(args, "OOOO", &game, &info, &team, &act)) return NULL;
    long max_teams, team_dim, global_dim, state_dim, act_dim;
    int blind;
    if (feat_info_longs(info, &max_teams, &blind, &team_dim, &global_dim, &state_dim, &act_dim) < 0) return NULL;
    PyObject *buf = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)act_dim * 4);
    if (!buf) return NULL;
    memset(PyByteArray_AS_STRING(buf), 0, (size_t)act_dim * 4);
    long cidx = 0;
    if (feat_fill_action(game, info, team, act, (float *)PyByteArray_AS_STRING(buf), &cidx) < 0) {
        Py_DECREF(buf);
        return NULL;
    }
    PyObject *ci = PyLong_FromLong(cidx);
    if (!ci) { Py_DECREF(buf); return NULL; }
    PyObject *ret = PyTuple_Pack(2, buf, ci);
    Py_DECREF(buf);
    Py_DECREF(ci);
    return ret;
}

static PyObject *
fc_feature_actions(PyObject *self, PyObject *args)
{
    PyObject *game, *info, *team, *actions;
    if (!PyArg_ParseTuple(args, "OOOO", &game, &info, &team, &actions)) return NULL;
    long max_teams, team_dim, global_dim, state_dim, act_dim;
    int blind;
    if (feat_info_longs(info, &max_teams, &blind, &team_dim, &global_dim, &state_dim, &act_dim) < 0) return NULL;
    PyObject *seq = PySequence_Fast(actions, "actions");
    if (!seq) return NULL;
    Py_ssize_t na = PySequence_Fast_GET_SIZE(seq);
    Py_ssize_t rows = na + 1; /* 末尾 STOP */
    PyObject *abuf = PyByteArray_FromStringAndSize(NULL, rows * (Py_ssize_t)act_dim * 4);
    PyObject *cbuf = PyByteArray_FromStringAndSize(NULL, rows * (Py_ssize_t)sizeof(long long));
    if (!abuf || !cbuf) {
        Py_XDECREF(abuf); Py_XDECREF(cbuf); Py_DECREF(seq);
        return NULL;
    }
    float *ap = (float *)PyByteArray_AS_STRING(abuf);
    long long *cp = (long long *)PyByteArray_AS_STRING(cbuf);
    memset(ap, 0, (size_t)rows * (size_t)act_dim * sizeof(float));
    memset(cp, 0, (size_t)rows * sizeof(long long));
    for (Py_ssize_t i = 0; i < na; i++) {
        PyObject *act = PySequence_Fast_GET_ITEM(seq, i);
        long cidx = 0;
        if (feat_fill_action(game, info, team, act, ap + i * act_dim, &cidx) < 0) {
            Py_DECREF(abuf); Py_DECREF(cbuf); Py_DECREF(seq);
            return NULL;
        }
        cp[i] = (long long)cidx;
    }
    {
        long cidx = 0;
        if (feat_fill_action(game, info, team, Py_None, ap + na * act_dim, &cidx) < 0) {
            Py_DECREF(abuf); Py_DECREF(cbuf); Py_DECREF(seq);
            return NULL;
        }
        cp[na] = (long long)cidx;
    }
    Py_DECREF(seq);
    PyObject *ret = PyTuple_Pack(2, abuf, cbuf);
    Py_DECREF(abuf); Py_DECREF(cbuf);
    return ret;
}

static PyMethodDef fc_methods[] = {
    {"clone", fc_clone, METH_VARARGS, "C 版 clone_game：快速深拷贝一个 Game 局面"},
    {"set_effect_type", fc_set_effect_type, METH_VARARGS, "注入 Effect 类"},
    {"evaluate", fc_evaluate, METH_VARARGS, "ai/env.py evaluate() 的 C 版"},
    {"energy_cap", fc_energy_cap, METH_VARARGS, "Game.energy_cap 的 C 版"},
    {"energy_mode", fc_energy_mode, METH_VARARGS, "Game.energy_mode 的 C 版"},
    {"ult_ready", fc_ult_ready, METH_VARARGS, "Game.ult_ready 的 C 版"},
    {"kit", fc_kit, METH_VARARGS, "Assets.kit 的 C 版"},
    {"target_combos", fc_target_combos, METH_VARARGS, "env.target_combos 的 C 版"},
    {"choices_variants", fc_choices_variants, METH_VARARGS, "env._choices_variants 的 C 版"},
    {"energy_options", fc_energy_options, METH_VARARGS, "env.energy_options 的 C 版"},
    {"alloc_variants", fc_alloc_variants, METH_VARARGS, "env._alloc_variants 的 C 版"},
    {"action_args_variants", fc_action_args_variants, METH_VARARGS, "env.action_args_variants 的 C 版"},
    {"vm_run", fc_vm_run, METH_VARARGS, "C 版 SKL 虚拟机解释循环"},
    {"set_vm_error", fc_set_vm_error, METH_VARARGS, "注册 VMError 异常类"},
    {"set_card_type", fc_set_card_type, METH_VARARGS, "注册 Card 类型（给 list_contains 剪枝用）"},
    {"list_contains", fc_list_contains, METH_VARARGS, "list 成员检查的 C 版（等价 in）"},
    {"trigger_passives", fc_trigger_passives, METH_VARARGS, "Game.trigger_passives 的 C 版"},
    {"trigger_other_turn_start", fc_trigger_other_turn_start, METH_VARARGS, "Game._trigger_other_turn_start 的 C 版"},
    {"set_isa", fc_set_isa, METH_VARARGS, "设置 SELF/AEM/ALL 掩码常量"},
    {"set_runtime", fc_set_runtime, METH_VARARGS, "设置 CastContext/VM/VMError/INPUTS"},
    {"set_trm", fc_set_trm, METH_VARARGS, "设置 TRM_IMM/TRM_FPTR"},
    {"set_speed_tables", fc_set_speed_tables, METH_VARARGS, "设置 TYPE_SPEED/PATH_BONUS 速度表"},
    {"reset_scratch", fc_reset_scratch, METH_VARARGS, "清零 0x80..0xCF 草稿区"},
    {"greedy_pick", fc_greedy_pick, METH_VARARGS, "GreedyAI.choose 的 C 版"},
    {"enumerate_actions", fc_enumerate_actions, METH_VARARGS, "ai/env.py enumerate_actions 的 C 版"},
    {"set_action_type", fc_set_action_type, METH_VARARGS, "注册 Action 类型"},
    {"static_score", fc_static_score, METH_VARARGS, "ai/baselines.py static_score 的 C 版"},
    {"skill_options", fc_skill_options, METH_VARARGS, "Game.skill_options 的 C 版"},
    {"basic_option", fc_basic_option, METH_VARARGS, "Game.basic_option 的 C 版"},
    {"recast_options", fc_recast_options, METH_VARARGS, "Game.recast_options 的 C 版"},
    {"card_eq", fc_card_eq, METH_VARARGS, "Card.__eq__ 的 C 版"},
    {"team_has_effect", fc_team_has_effect, METH_VARARGS, "Team.has_effect 的 C 版"},
    {"team_effect_count", fc_team_effect_count, METH_VARARGS, "Team.effect_count 的 C 版"},
    {"team_effect_sum", fc_team_effect_sum, METH_VARARGS, "Team.effect_sum(*keys) 的 C 版"},
    {"team_effects_of", fc_team_effects_of, METH_VARARGS, "Team.effects_of(key,eid) 的 C 版"},
    {"scale_digits_static", fc_scale_digits, METH_VARARGS, "_scale_digits 的 C 版"},
    {"feature_state", fc_feature_state, METH_VARARGS, "ai/features.py state_vec 的 C 版"},
    {"feature_hand", fc_feature_hand, METH_VARARGS, "ai/features.py encode_hand 的 C 版"},
    {"feature_full", fc_feature_full, METH_VARARGS, "ai/features.py encode_full 的 C 版"},
    {"feature_action", fc_feature_action, METH_VARARGS, "ai/features.py action_vec 的 C 版"},
    {"feature_actions", fc_feature_actions, METH_VARARGS, "ai/features.py collate_actions 的 C 版"},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef fc_module = {PyModuleDef_HEAD_INIT, "_fastclone", "C 加速的局面克隆", -1, fc_methods};

PyMODINIT_FUNC
PyInit__fastclone(void)
{
    PyObject *m = PyModule_Create(&fc_module);
    if (!m)
        return NULL;
    k_uid = PyUnicode_InternFromString("uid");
    k_key = PyUnicode_InternFromString("key");
    k_name = PyUnicode_InternFromString("name");
    k_elem = PyUnicode_InternFromString("elem");
    k_path = PyUnicode_InternFromString("path");
    k_stars = PyUnicode_InternFromString("stars");
    k_energy = PyUnicode_InternFromString("energy");
    k_mem = PyUnicode_InternFromString("mem");
    k_basic_used = PyUnicode_InternFromString("basic_used");
    k_skill_used = PyUnicode_InternFromString("skill_used");
    k_extra_basic = PyUnicode_InternFromString("extra_basic");
    k_extra_basic_bonus = PyUnicode_InternFromString("extra_basic_bonus");
    k_cooldowns = PyUnicode_InternFromString("cooldowns");
    k_action_count = PyUnicode_InternFromString("action_count");
    k_alive = PyUnicode_InternFromString("alive");
    k_eid = PyUnicode_InternFromString("eid");
    k_data = PyUnicode_InternFromString("data");
    k_duration = PyUnicode_InternFromString("duration");
    k_source_uid = PyUnicode_InternFromString("source_uid");
    k_source_team = PyUnicode_InternFromString("source_team");
    k_av_left = PyUnicode_InternFromString("av_left");
    k_extra = PyUnicode_InternFromString("extra");
    k_amount = PyUnicode_InternFromString("amount");
    k_turns_left = PyUnicode_InternFromString("turns_left");
    k_tid = PyUnicode_InternFromString("tid");
    k_is_player = PyUnicode_InternFromString("is_player");
    k_hand = PyUnicode_InternFromString("hand");
    k_shields = PyUnicode_InternFromString("shields");
    k_effects = PyUnicode_InternFromString("effects");
    k_av = PyUnicode_InternFromString("av");
    k_sp = PyUnicode_InternFromString("sp");
    k_hand_limit = PyUnicode_InternFromString("hand_limit");
    k_extra_turns = PyUnicode_InternFromString("extra_turns");
    k_turn_skills = PyUnicode_InternFromString("turn_skills");
    k_turn_basics = PyUnicode_InternFromString("turn_basics");
    k_turn_damage = PyUnicode_InternFromString("turn_damage");
    k_stolen_this_turn = PyUnicode_InternFromString("stolen_this_turn");
    k_limbo = PyUnicode_InternFromString("limbo");
    k_limbo_return = PyUnicode_InternFromString("limbo_return");
    k_no_discard = PyUnicode_InternFromString("no_discard");
    k_used_auto_skill = PyUnicode_InternFromString("used_auto_skill");
    k_aura_applied = PyUnicode_InternFromString("aura_applied");
    k_duel = PyUnicode_InternFromString("duel");
    k_extra_turn_flag = PyUnicode_InternFromString("extra_turn_flag");
    k_turn_index = PyUnicode_InternFromString("turn_index");
    k_strange_energy = PyUnicode_InternFromString("strange_energy");
    k_gamble_k = PyUnicode_InternFromString("gamble_k");
    k_kits_str = PyUnicode_InternFromString("kits");
    {
        PyObject *mathmod = PyImport_ImportModule("math");
        if (mathmod) {
            math_log10_fn = PyObject_GetAttrString(mathmod, "log10");
            math_log_fn = PyObject_GetAttrString(mathmod, "log");
            Py_DECREF(mathmod);
        }
    }
    if (PyType_Ready(&FastMixin) < 0)
        return NULL;
    for (PyMethodDef *d = team_methoddefs; d->ml_name; d++) {
        PyObject *descr = PyDescr_NewMethod(&FastMixin, d);
        if (!descr)
            return NULL;
        PyObject *nm = PyUnicode_FromFormat("m_%s", d->ml_name);
        if (!nm || PyModule_AddObject(m, PyUnicode_AsUTF8(nm), descr) < 0) {
            Py_XDECREF(nm);
            Py_DECREF(descr);
            return NULL;
        }
        Py_DECREF(nm);
    }
    if (PyType_Ready(&AssetsMixin) < 0)
        return NULL;
    Py_INCREF(&AssetsMixin);
    PyModule_AddObject(m, "AssetsMixin", (PyObject *)&AssetsMixin);
    {
        PyObject *descr = PyDescr_NewMethod(&AssetsMixin, assets_methoddefs);
        if (!descr) return NULL;
        if (PyModule_AddObject(m, "am_kit", descr) < 0) { Py_DECREF(descr); return NULL; }
        PyObject *d2 = PyDescr_NewMethod(&AssetsMixin, assets_methoddefs + 1);
        if (!d2) return NULL;
        if (PyModule_AddObject(m, "am_impl_code", d2) < 0) { Py_DECREF(d2); return NULL; }
    }
    if (PyType_Ready(&CtxMixin) < 0)
        return NULL;
    Py_INCREF(&CtxMixin);
    PyModule_AddObject(m, "CtxMixin", (PyObject *)&CtxMixin);
    for (PyMethodDef *d = ctx_methoddefs; d->ml_name; d++)
    {
        PyObject *descr = PyDescr_NewMethod(&CtxMixin, d);
        if (!descr) return NULL;
        if (PyModule_AddObject(m, d->ml_name, descr) < 0) { Py_DECREF(descr); return NULL; }
    }
    if (PyType_Ready(&CardMixin) < 0)
        return NULL;
    Py_INCREF(&CardMixin);
    PyModule_AddObject(m, "CardMixin", (PyObject *)&CardMixin);
    {
        PyMethodDef *d = card_methoddefs;
        PyObject *descr = PyDescr_NewMethod(&CardMixin, d);
        if (!descr) return NULL;
        if (PyModule_AddObject(m, "cm_speed", descr) < 0) { Py_DECREF(descr); return NULL; }
    }
    if (PyType_Ready(&GameMixin) < 0)
        return NULL;
    Py_INCREF(&GameMixin);
    PyModule_AddObject(m, "GameMixin", (PyObject *)&GameMixin);
    Py_INCREF(&FastMixin);
    PyModule_AddObject(m, "TeamMixin", (PyObject *)&FastMixin);
    for (PyMethodDef *d = game_methoddefs; d->ml_name; d++) {
        PyObject *descr = PyDescr_NewMethod(&GameMixin, d);
        if (!descr)
            return NULL;
        PyObject *nm = PyUnicode_FromFormat("gm_%s", d->ml_name);
        if (!nm || PyModule_AddObject(m, PyUnicode_AsUTF8(nm), descr) < 0) {
            Py_XDECREF(nm);
            Py_DECREF(descr);
            return NULL;
        }
        Py_DECREF(nm);
    }
    k_teams = PyUnicode_InternFromString("teams");
    k_deck = PyUnicode_InternFromString("deck");
    k_discard_pile = PyUnicode_InternFromString("discard_pile");
    k_current_team = PyUnicode_InternFromString("current_team");
    k_extra_ready = PyUnicode_InternFromString("_extra_ready");
    k_winner = PyUnicode_InternFromString("winner");
    k_controllers = PyUnicode_InternFromString("controllers");
    k_turn_hooks = PyUnicode_InternFromString("turn_hooks");
    k_human_tids = PyUnicode_InternFromString("human_tids");
    k_log = PyUnicode_InternFromString("log");
    s_skills = PyUnicode_InternFromString("skills");
    s_kind = PyUnicode_InternFromString("kind");
    s_skill = PyUnicode_InternFromString("skill");
    s_enhanced_skill = PyUnicode_InternFromString("enhanced_skill");
    s_sp_cost = PyUnicode_InternFromString("sp_cost");
    s_uses_per_turn = PyUnicode_InternFromString("uses_per_turn");
    s_LOCK5 = PyUnicode_InternFromString("LOCK5");
    s_FORM = PyUnicode_InternFromString("FORM");
    s_silverwolf999 = PyUnicode_InternFromString("silverwolf999");
    s_enhanced_basic = PyUnicode_InternFromString("enhanced_basic");
    s_basic = PyUnicode_InternFromString("basic");
    s_standard = PyUnicode_InternFromString("standard");
    s_requires_effect = PyUnicode_InternFromString("requires_effect");
    s_blocked_by_effect = PyUnicode_InternFromString("blocked_by_effect");
    s_requires_effect_min = PyUnicode_InternFromString("requires_effect_min");
    s_effect = PyUnicode_InternFromString("effect");
    s_min = PyUnicode_InternFromString("min");
    s_JUNGONG = PyUnicode_InternFromString("JUNGONG");
    s_skill_name = PyUnicode_InternFromString("skill_name");
    s_targets = PyUnicode_InternFromString("targets");
    s_use_energy = PyUnicode_InternFromString("use_energy");
    s_uid_counter = PyUnicode_InternFromString("uid_counter");
    s_char = PyUnicode_InternFromString("char");
    s_type_k = PyUnicode_InternFromString("type");
    s_init_mem = PyUnicode_InternFromString("init_mem");
    s_kit_m = PyUnicode_InternFromString("kit");
    s_random_m = PyUnicode_InternFromString("random");
    s_season_mechanic = PyUnicode_InternFromString("season_mechanic");
    s_du_ming = PyUnicode_InternFromString("赌命");
    s_target_self = PyUnicode_InternFromString("target_self");
    s_needs = PyUnicode_InternFromString("needs");
    s_card_uid = PyUnicode_InternFromString("card_uid");
    s_args = PyUnicode_InternFromString("args");
    s_label = PyUnicode_InternFromString("label");
    s_recast = PyUnicode_InternFromString("recast");
    s_game_over = PyUnicode_InternFromString("game_over");
    s_action_type_nm = PyUnicode_InternFromString("Action");
    s_ult = PyUnicode_InternFromString("ult");
    s_empty_str = PyUnicode_FromString("");
    s_lit_qn = PyUnicode_InternFromString(" 用奇能");
    s_lit_pg = PyUnicode_InternFromString(" 普攻→");
    s_lit_sp = PyUnicode_InternFromString(" ");
    s_lit_arrow = PyUnicode_InternFromString("→");
    s_lit_argseq = PyUnicode_InternFromString(" args=");
    s_lit_jg = PyUnicode_InternFromString("军工重放 ");
    s_lit_ult = PyUnicode_InternFromString(" 终结技→");
    s_passives = PyUnicode_InternFromString("passives");
    s_trigger = PyUnicode_InternFromString("trigger");
    s_impl_k = PyUnicode_InternFromString("impl");
    s_passive_kind = PyUnicode_InternFromString("passive");
    s_other_turn_start = PyUnicode_InternFromString("other_turn_start");
    s_pcache = PyUnicode_InternFromString("_fc_passives_map");
    s_av_clock = PyUnicode_InternFromString("av_clock");
    s_TAUNT = PyUnicode_InternFromString("TAUNT");
    s_duel_a = PyUnicode_InternFromString("a");
    s_duel_b = PyUnicode_InternFromString("b");
    s_energy_mode_k = PyUnicode_InternFromString("energy_mode");
    s_assets_k = PyUnicode_InternFromString("assets");
    s_kits_k = PyUnicode_InternFromString("kits");
    s_BURN_FULL = PyUnicode_InternFromString("BURN_FULL");
    s_AHHA_TIME = PyUnicode_InternFromString("AHHA_TIME");
    s_charge = PyUnicode_InternFromString("charge");
    s_clara = PyUnicode_InternFromString("clara");
    s_on_gain_card = PyUnicode_InternFromString("on_gain_card");
    s_clara_pg = PyUnicode_InternFromString("clara:passive_gain");
    s_apply_aura = PyUnicode_InternFromString("apply_aura");
    s_digit_bonus = PyUnicode_InternFromString("digit_bonus");
    s_last_damage_a = PyUnicode_InternFromString("last_damage");
    s_last_hit_a = PyUnicode_InternFromString("last_hit");
    s_rng = PyUnicode_InternFromString("rng");
    s_ui = PyUnicode_InternFromString("ui");
    s_impl_code = PyUnicode_InternFromString("impl_code");
    s_run_instant = PyUnicode_InternFromString("run_instant");
    s_hit_check = PyUnicode_InternFromString("hit_check");
    s_add_effect = PyUnicode_InternFromString("add_effect");
    s_clear_effects_on = PyUnicode_InternFromString("clear_effects_on");
    s_effect_meta_by_id = PyUnicode_InternFromString("effect_meta_by_id");
    s_apply_packet = PyUnicode_InternFromString("apply_packet");
    s_draw_cards = PyUnicode_InternFromString("draw_cards");
    s_grant_extra_turn = PyUnicode_InternFromString("grant_extra_turn");
    s_say = PyUnicode_InternFromString("say");
    s_instant = PyUnicode_InternFromString("instant");
    s_MUTATE = PyUnicode_InternFromString("MUTATE");
    s_dot1f = PyUnicode_InternFromString(".1f");
    s_plusd = PyUnicode_InternFromString("+d");
    s_run = PyUnicode_InternFromString("run");
    s_game_a = PyUnicode_InternFromString("game");
    s_team_a = PyUnicode_InternFromString("team");
    s_caster_a = PyUnicode_InternFromString("caster");
    s_targets_a = PyUnicode_InternFromString("targets");
    s_args_a = PyUnicode_InternFromString("args");
    s_av_a = PyUnicode_InternFromString("av");
    s_mem_a = PyUnicode_InternFromString("mem");
    s_effect_sum_m = PyUnicode_InternFromString("effect_sum");
    s_resolve_mask_m = PyUnicode_InternFromString("resolve_mask");
    g_float_zero = PyFloat_FromDouble(0.0);
    f_eps = PyFloat_FromDouble(1e-9);
    if (!empty_tuple) empty_tuple = PyTuple_New(0);
    m_zero = PyLong_FromLong(0);
    m_one = PyLong_FromLong(1);
    m_two = PyLong_FromLong(2);
    m_three = PyLong_FromLong(3);
    m_five = PyLong_FromLong(5);
    m_six = PyLong_FromLong(6);
    s2_auto = PyUnicode_InternFromString("auto");
    s2_aura = PyUnicode_InternFromString("aura");
    s2_BASIC_UP = PyUnicode_InternFromString("BASIC_UP");
    s2_BASIC_FLAT = PyUnicode_InternFromString("BASIC_FLAT");
    s2_SW_AMP = PyUnicode_InternFromString("SW_AMP");
    s2_SPARK = PyUnicode_InternFromString("SPARK");
    s2_extra_bonus = PyUnicode_InternFromString("extra_bonus");
    s2_sample = PyUnicode_InternFromString("sample");
    s2_shuffle = PyUnicode_InternFromString("shuffle");
    s2_ask_cards = PyUnicode_InternFromString("ask_cards");
    s2_prompt = PyUnicode_InternFromString("prompt");
    s2_gamble_times_m = PyUnicode_InternFromString("_gamble_times");
    s2_handle_death_m = PyUnicode_InternFromString("_handle_death");
    s2_choose_hand_m = PyUnicode_InternFromString("_choose_from_hand");
    s2_hand = PyUnicode_InternFromString("hand");
    s2_discard = PyUnicode_InternFromString("discard");
    s2_deck_bottom = PyUnicode_InternFromString("deck_bottom");
    s2_comma_space = PyUnicode_InternFromString(", ");
    s2_id = PyUnicode_InternFromString("id");
    s2_instant = PyUnicode_InternFromString("instant");
    s2_stack = PyUnicode_InternFromString("stack");
    s2_stack_max = PyUnicode_InternFromString("stack_max");
    s2_refresh = PyUnicode_InternFromString("refresh");
    s2_av_start = PyUnicode_InternFromString("av_start");
    s2_HIT_UP = PyUnicode_InternFromString("HIT_UP");
    s2_RES_UP = PyUnicode_InternFromString("RES_UP");
    s2_randrange = PyUnicode_InternFromString("randrange");
    s2_debuff = PyUnicode_InternFromString("debuff");
    s2_kafka = PyUnicode_InternFromString("kafka");
    s2_kafka_immune = PyUnicode_InternFromString("kafka_immune");
    s2_effect_by_key_m = PyUnicode_InternFromString("effect_by_key");
    s2_base_prob = PyUnicode_InternFromString("base_prob");
    s2_neg_one = PyLong_FromLong(-1);
    s2_programs = PyUnicode_InternFromString("programs");
    return m;
}
