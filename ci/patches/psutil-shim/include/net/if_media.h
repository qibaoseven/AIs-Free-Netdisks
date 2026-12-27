#ifndef _PSUTIL_SHIM_IF_MEDIA_H
#define _PSUTIL_SHIM_IF_MEDIA_H
#define IFM_TYPE(x)   ((x) & 0xff00)
#define IFM_SUBTYPE(x) ((x) & 0x3f)
#define IFM_ETHER     0x2000
#define IFM_TOKEN     0x4000
#define IFM_FDDI      0x6000
#define IFM_IEEE80211 0x8000
#define IFM_FDX       0x100
#define IFM_HDX       0x200
#define IFM_10_T 1
#define IFM_10_2 2
#define IFM_10_5 3
#define IFM_10_STP 4
#define IFM_10_FL 5
#define IFM_100_TX 6
#define IFM_100_FX 7
#define IFM_100_T4 8
#define IFM_100_VG 9
#define IFM_100_T2 10
#define IFM_1000_SX 11
#define IFM_1000_LX 12
#define IFM_1000_CX 13
#define IFM_1000_TX 14
#define IFM_1000_FX 15
#define IFM_1000_T 16
#define IFM_10G_LR 17
#define IFM_10G_SR 18
#define IFM_10G_CX4 19
#define IFM_10G_T 20
#define IFM_10G_TWINAX 21
#define IFM_10G_TWINAX_LONG 22
#define IFM_2500_SX 23
#define IFM_HPNA_1 24
#define IFM_TOK_STP4 1
#define IFM_TOK_STP16 2
#define IFM_TOK_UTP4 3
#define IFM_TOK_UTP16 4
#define IFM_TOK_STP100 5
#define IFM_TOK_UTP100 6
#define IFM_IEEE80211_FH1 1
#define IFM_IEEE80211_FH2 2
#define IFM_IEEE80211_DS1 3
#define IFM_IEEE80211_DS2 4
#define IFM_IEEE80211_DS5 5
#define IFM_IEEE80211_DS11 6
#define IFM_IEEE80211_DS22 7
#endif
