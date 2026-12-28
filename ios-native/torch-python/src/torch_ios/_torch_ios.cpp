// _torch_ios: CPython extension binding to LibTorch-Lite + Metal for iOS.
// Built for CPython 3.15 (iOS arm64) against PyTorch v2.8.0 LibTorch-Lite.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <torch/csrc/jit/mobile/import.h>
#include <torch/csrc/jit/mobile/module.h>
#include <ATen/ATen.h>
#include <c10/core/Device.h>
#include <c10/util/Exception.h>

#include <cstring>
#include <string>
#include <vector>

namespace {

at::Device parse_device(const char* s) {
  std::string d(s);
  if (d == "metal" || d == "mps" || d == "gpu") return at::Device(at::kMetal);
  if (d == "cpu") return at::Device(at::kCPU);
  if (d.rfind("metal:", 0) == 0) return at::Device(at::kMetal, std::stoi(d.substr(6)));
  if (d.rfind("cpu:", 0) == 0) return at::Device(at::kCPU, std::stoi(d.substr(4)));
  throw std::runtime_error("unsupported device: " + d + " (use 'metal' or 'cpu')");
}

at::ScalarType buffer_dtype(const Py_buffer& v) {
  std::string fmt = v.format ? v.format : "";
  while (!fmt.empty() && (fmt[0] == '@' || fmt[0] == '=')) fmt.erase(0, 1);
  if (!fmt.empty() && fmt[0] == '>') throw std::runtime_error("big-endian buffers are not supported");
  if (!fmt.empty() && fmt[0] == '<') fmt.erase(0, 1);
  char c = fmt.empty() ? '\0' : fmt[0];
  switch (c) {
    case 'f': if (v.itemsize == 4) return at::kFloat; break;
    case 'd': if (v.itemsize == 8) return at::kDouble; break;
    case 'e': if (v.itemsize == 2) return at::kHalf; break;
    case '?': return at::kBool;
    case 'b': return at::kChar;
    case 'B': return at::kByte;
    case 'h': if (v.itemsize == 2) return at::kShort; break;
    case 'H': if (v.itemsize == 2) return at::kUInt16; break;
    case 'i': if (v.itemsize == 4) return at::kInt; break;
    case 'I': if (v.itemsize == 4) return at::kUInt32; break;
    case 'l':
    case 'L':
    case 'q':
    case 'Q':
    case 'n':
    case 'N':
      if (v.itemsize == 8) return (c == 'Q' || c == 'L' || c == 'N') ? at::kUInt64 : at::kLong;
      if (v.itemsize == 4) return (c == 'Q' || c == 'L' || c == 'N') ? at::kUInt32 : at::kInt;
      break;
    default: break;
  }
  throw std::runtime_error(std::string("unsupported buffer format '") + fmt + "' (itemsize=" + std::to_string(v.itemsize) + ")");
}

at::Tensor tensor_from_buffer(PyObject* obj, at::Device device) {
  Py_buffer view;
  if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
    throw std::runtime_error("object does not expose a C-contiguous buffer (use numpy.ascontiguousarray)");
  }
  try {
    at::ScalarType dt = buffer_dtype(view);
    std::vector<int64_t> sizes;
    sizes.reserve(view.ndim);
    for (int i = 0; i < view.ndim; ++i) sizes.push_back(view.shape[i]);
    at::Tensor t = at::empty(sizes, at::TensorOptions().dtype(dt).device(at::kCPU));
    size_t nbytes = static_cast<size_t>(t.numel()) * static_cast<size_t>(t.element_size());
    if (view.len < 0 || static_cast<size_t>(view.len) < nbytes) {
      throw std::runtime_error("buffer too small for tensor shape");
    }
    std::memcpy(t.data_ptr(), view.buf, nbytes);
    PyBuffer_Release(&view);
    if (device.type() != at::kCPU) t = t.to(device);
    return t;
  } catch (...) {
    PyBuffer_Release(&view);
    throw;
  }
}

c10::IValue ivalue_from_py(PyObject* obj, at::Device device) {
  if (obj == Py_None) return c10::IValue();
  if (PyBool_Check(obj)) return c10::IValue(obj == Py_True);
  if (PyLong_Check(obj)) {
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow) throw std::runtime_error("integer too large for int64");
    if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); throw std::runtime_error("invalid int"); }
    return c10::IValue(static_cast<int64_t>(v));
  }
  if (PyFloat_Check(obj)) return c10::IValue(PyFloat_AS_DOUBLE(obj));
  if (PyUnicode_Check(obj)) {
    Py_ssize_t len = 0;
    const char* s = PyUnicode_AsUTF8AndSize(obj, &len);
    if (!s) throw std::runtime_error("invalid utf-8 string");
    return c10::IValue(std::string(s, len));
  }
  if (PyList_Check(obj) || PyTuple_Check(obj)) {
    PyObject* seq = obj;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);
    bool all_tensors = true;
    std::vector<c10::IValue> vals;
    vals.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
      vals.push_back(ivalue_from_py(items[i], device));
      if (!vals.back().isTensor()) all_tensors = false;
    }
    if (PyList_Check(obj)) {
      if (all_tensors) {
        c10::TypePtr elem_type = c10::TensorType::get();
        c10::impl::GenericList list{elem_type};
        for (auto& v : vals) list.push_back(v);
        return c10::IValue(list);
      }
      c10::TypePtr elem_type = c10::AnyType::get();
      c10::impl::GenericList list{elem_type};
      for (auto& v : vals) list.push_back(v);
      return c10::IValue(list);
    }
    return c10::IValue(c10::ivalue::Tuple::create(std::move(vals)));
  }
  if (PyDict_Check(obj)) {
    c10::impl::GenericDict dict(c10::StringType::get(), c10::AnyType::get());
    PyObject *key, *val;
    Py_ssize_t pos = 0;
    while (PyDict_Next(obj, &pos, &key, &val)) {
      if (!PyUnicode_Check(key)) throw std::runtime_error("dict keys must be str");
      const char* s = PyUnicode_AsUTF8(key);
      if (!s) throw std::runtime_error("invalid dict key");
      dict.insert(std::string(s), ivalue_from_py(val, device));
    }
    return c10::IValue(dict);
  }
  if (PyObject_CheckBuffer(obj)) return c10::IValue(tensor_from_buffer(obj, device));
  throw std::runtime_error("unsupported argument type (use numpy array / buffer / number / str / list / dict)");
}

const char* numpy_dtype(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return "float32";
    case at::kDouble: return "float64";
    case at::kHalf: return "float16";
    case at::kBFloat16: return "float32";  // note: bfloat16 upcast below
    case at::kLong: return "int64";
    case at::kInt: return "int32";
    case at::kShort: return "int16";
    case at::kChar: return "int8";
    case at::kByte: return "uint8";
    case at::kBool: return "bool";
    case at::kUInt16: return "uint16";
    case at::kUInt32: return "uint32";
    case at::kUInt64: return "uint64";
    default: throw std::runtime_error("unsupported tensor dtype for numpy export");
  }
}

PyObject* tensor_to_numpy(const at::Tensor& in) {
  at::Tensor t = in.detach();
  if (t.device().type() != at::kCPU) t = t.to(at::kCPU);
  if (t.scalar_type() == at::kBFloat16) t = t.to(at::kFloat);
  t = t.contiguous();
  const char* dt = numpy_dtype(t.scalar_type());
  PyObject* ba = PyByteArray_FromStringAndSize(
      static_cast<const char*>(t.data_ptr()),
      static_cast<Py_ssize_t>(static_cast<size_t>(t.numel()) * static_cast<size_t>(t.element_size())));
  if (!ba) return nullptr;
  PyObject* np = PyImport_ImportModule("numpy");
  if (!np) { Py_DECREF(ba); return nullptr; }
  PyObject* frombuffer = PyObject_GetAttrString(np, "frombuffer");
  Py_DECREF(np);
  if (!frombuffer) { Py_DECREF(ba); return nullptr; }
  PyObject* arr = PyObject_CallFunction(frombuffer, "Os", ba, dt);
  Py_DECREF(frombuffer);
  Py_DECREF(ba);
  if (!arr) return nullptr;
  if (t.dim() == 0) return arr;
  PyObject* shape = PyTuple_New(t.dim());
  if (!shape) { Py_DECREF(arr); return nullptr; }
  for (int64_t i = 0; i < t.dim(); ++i) PyTuple_SET_ITEM(shape, i, PyLong_FromLongLong(t.size(i)));
  PyObject* reshaped = PyObject_CallMethod(arr, "reshape", "O", shape);
  Py_DECREF(shape);
  Py_DECREF(arr);
  return reshaped;
}

PyObject* py_from_ivalue(const c10::IValue& v) {
  if (v.isNone()) Py_RETURN_NONE;
  if (v.isBool()) return PyBool_FromLong(v.toBool());
  if (v.isInt()) return PyLong_FromLongLong(v.toInt());
  if (v.isDouble()) return PyFloat_FromDouble(v.toDouble());
  if (v.isString()) { const auto& s = v.toStringRef(); return PyUnicode_FromStringAndSize(s.data(), s.size()); }
  if (v.isTensor()) return tensor_to_numpy(v.toTensor());
  if (v.isTuple()) {
    auto t = v.toTuple();
    PyObject* out = PyTuple_New(static_cast<Py_ssize_t>(t->elements().size()));
    if (!out) return nullptr;
    for (size_t i = 0; i < t->elements().size(); ++i) {
      PyObject* item = py_from_ivalue(t->elements()[i]);
      if (!item) { Py_DECREF(out); return nullptr; }
      PyTuple_SET_ITEM(out, static_cast<Py_ssize_t>(i), item);
    }
    return out;
  }
  if (v.isIntList()) {
    auto l = v.toIntList();
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(l.size()));
    if (!out) return nullptr;
    for (size_t i = 0; i < l.size(); ++i) PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), PyLong_FromLongLong(l[i]));
    return out;
  }
  if (v.isDoubleList()) {
    auto l = v.toDoubleList();
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(l.size()));
    if (!out) return nullptr;
    for (size_t i = 0; i < l.size(); ++i) PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), PyFloat_FromDouble(l[i]));
    return out;
  }
  if (v.isBoolList()) {
    auto l = v.toBoolList();
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(l.size()));
    if (!out) return nullptr;
    for (size_t i = 0; i < l.size(); ++i) PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), PyBool_FromLong(l[i]));
    return out;
  }
  if (v.isList()) {
    auto l = v.toList();
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(l.size()));
    if (!out) return nullptr;
    for (size_t i = 0; i < l.size(); ++i) {
      PyObject* item = py_from_ivalue(l.get(i));
      if (!item) { Py_DECREF(out); return nullptr; }
      PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), item);
    }
    return out;
  }
  if (v.isGenericDict()) {
    auto d = v.toGenericDict();
    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    for (auto& kv : d) {
      PyObject* k = py_from_ivalue(kv.key());
      PyObject* val = py_from_ivalue(kv.value());
      if (!k || !val || PyDict_SetItem(out, k, val) != 0) {
        Py_XDECREF(k); Py_XDECREF(val); Py_DECREF(out); return nullptr;
      }
      Py_DECREF(k); Py_DECREF(val);
    }
    return out;
  }
  PyErr_SetString(PyExc_TypeError, "unsupported TorchScript return type");
  return nullptr;
}

struct TorchModuleObject {
  PyObject_HEAD
  torch::jit::mobile::Module* module;
  at::Device device;
};

void module_dealloc(PyObject* self_obj) {
  auto* self = reinterpret_cast<TorchModuleObject*>(self_obj);
  delete self->module;
  self->module = nullptr;
  PyObject_Del(self_obj);
}

PyObject* run_module(TorchModuleObject* self, PyObject* args, PyObject* kwargs, const char* method_name) {
  if (kwargs && PyDict_Size(kwargs) > 0) {
    PyErr_SetString(PyExc_TypeError, "keyword arguments are not supported");
    return nullptr;
  }
  if (!self->module) {
    PyErr_SetString(PyExc_RuntimeError, "module is not initialized");
    return nullptr;
  }
  try {
    Py_ssize_t n = PyTuple_GET_SIZE(args);
    std::vector<c10::IValue> inputs;
    inputs.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
      inputs.push_back(ivalue_from_py(PyTuple_GET_ITEM(args, i), self->device));
    }
    c10::IValue out;
    if (std::strcmp(method_name, "forward") == 0) {
      out = self->module->forward(std::move(inputs));
    } else {
      auto m = self->module->get_method(method_name);
      out = m(std::move(inputs));
    }
    return py_from_ivalue(out);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "unknown LibTorch error");
    return nullptr;
  }
}

PyObject* module_forward(PyObject* self_obj, PyObject* args, PyObject* kwargs) {
  return run_module(reinterpret_cast<TorchModuleObject*>(self_obj), args, kwargs, "forward");
}

PyObject* module_run_method(PyObject* self_obj, PyObject* args) {
  if (PyTuple_GET_SIZE(args) < 1 || !PyUnicode_Check(PyTuple_GET_ITEM(args, 0))) {
    PyErr_SetString(PyExc_TypeError, "run_method(name, *args) requires a method name string");
    return nullptr;
  }
  const char* name = PyUnicode_AsUTF8(PyTuple_GET_ITEM(args, 0));
  if (!name) return nullptr;
  PyObject* call_args = PyTuple_GetSlice(args, 1, PyTuple_GET_SIZE(args));
  if (!call_args) return nullptr;
  PyObject* out = run_module(reinterpret_cast<TorchModuleObject*>(self_obj), call_args, nullptr, name);
  Py_DECREF(call_args);
  return out;
}

PyObject* module_call(PyObject* self_obj, PyObject* args, PyObject* kwargs) {
  return module_forward(self_obj, args, kwargs);
}

PyObject* module_named_parameters(PyObject* self_obj, PyObject* ignored) {
  auto* self = reinterpret_cast<TorchModuleObject*>(self_obj);
  if (!self->module) { PyErr_SetString(PyExc_RuntimeError, "module is not initialized"); return nullptr; }
  try {
    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    for (const auto& kv : self->module->named_parameters()) {
      PyObject* val = py_from_ivalue(c10::IValue(kv.second));
      if (!val || PyDict_SetItemString(out, kv.first.c_str(), val) != 0) {
        Py_XDECREF(val); Py_DECREF(out); return nullptr;
      }
      Py_DECREF(val);
    }
    return out;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

PyObject* module_repr(PyObject* self_obj) {
  auto* self = reinterpret_cast<TorchModuleObject*>(self_obj);
  if (!self->module) return PyUnicode_FromString("<torch_ios.Module (empty)>");
  try {
    return PyUnicode_FromFormat("<torch_ios.Module %s>", self->module->name().c_str());
  } catch (...) {
    return PyUnicode_FromString("<torch_ios.Module>");
  }
}

PyMethodDef module_methods[] = {
    {"forward", reinterpret_cast<PyCFunction>(module_forward), METH_VARARGS | METH_KEYWORDS, "Run the module's forward method with numpy arrays / buffers."},
    {"run_method", reinterpret_cast<PyCFunction>(module_run_method), METH_VARARGS, "Run an exported method by name: run_method(name, *args)."},
    {"named_parameters", reinterpret_cast<PyCFunction>(module_named_parameters), METH_NOARGS, "Return {name: numpy.ndarray} for all parameters."},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject TorchModuleType = { PyVarObject_HEAD_INIT(nullptr, 0) };

PyObject* ext_load(PyObject* ignored, PyObject* args, PyObject* kwargs) {
  static const char* kwlist[] = {"path", "device", nullptr};
  const char* path = nullptr;
  const char* device = "metal";
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "s|s:load", const_cast<char**>(kwlist), &path, &device)) return nullptr;
  try {
    // Load the module on CPU: mobile Metal models keep CPU constants and use
    // metal_prepack ops; inputs are moved to the requested device at call time.
    at::Device dev = parse_device(device);
    auto mod = torch::jit::_load_for_mobile(std::string(path));
    auto* self = PyObject_New(TorchModuleObject, &TorchModuleType);
    if (!self) return nullptr;
    self->module = nullptr;
    self->device = dev;
    self->module = new torch::jit::mobile::Module(std::move(mod));
    return reinterpret_cast<PyObject*>(self);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "failed to load TorchScript Lite model");
    return nullptr;
  }
}

PyObject* ext_parse_device(PyObject* ignored, PyObject* args) {
  const char* s = nullptr;
  if (!PyArg_ParseTuple(args, "s", &s)) return nullptr;
  try {
    auto d = parse_device(s);
    return PyUnicode_FromString(d.type() == at::kMetal ? "metal" : "cpu");
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

PyMethodDef ext_methods[] = {
    {"load", reinterpret_cast<PyCFunction>(ext_load), METH_VARARGS | METH_KEYWORDS, "load(path, device='metal') -> torch_ios.Module (TorchScript Lite interpreter)."},
    {"parse_device", ext_parse_device, METH_VARARGS, "Return normalized device name ('metal'/'cpu') or raise ValueError."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef ext_module = {
    PyModuleDef_HEAD_INIT, "_torch_ios", "LibTorch-Lite + Metal Python binding for iOS", -1, ext_methods
};

}  // namespace

PyMODINIT_FUNC PyInit__torch_ios(void) {
  TorchModuleType.tp_name = "torch_ios._torch_ios.Module";
  TorchModuleType.tp_basicsize = sizeof(TorchModuleObject);
  TorchModuleType.tp_dealloc = module_dealloc;
  TorchModuleType.tp_repr = module_repr;
  TorchModuleType.tp_call = module_call;
  TorchModuleType.tp_methods = module_methods;
  TorchModuleType.tp_flags = Py_TPFLAGS_DEFAULT;
  TorchModuleType.tp_doc = "TorchScript Lite module loaded on CPU or Metal.";
  TorchModuleType.tp_new = PyType_GenericNew;
  if (PyType_Ready(&TorchModuleType) < 0) return nullptr;
  PyObject* m = PyModule_Create(&ext_module);
  if (!m) return nullptr;
  Py_INCREF(&TorchModuleType);
  if (PyModule_AddObject(m, "Module", reinterpret_cast<PyObject*>(&TorchModuleType)) < 0) {
    Py_DECREF(&TorchModuleType);
    Py_DECREF(m);
    return nullptr;
  }
  PyModule_AddStringConstant(m, "__version__", "2.8.0-ios-lite-metal");
  return m;
}
