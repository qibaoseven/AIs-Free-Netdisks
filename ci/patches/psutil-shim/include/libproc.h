#ifndef _PSUTIL_SHIM_LIBPROC_H
#define _PSUTIL_SHIM_LIBPROC_H
#include <sys/types.h>
#include <sys/proc_info.h>
#ifdef __cplusplus
extern "C" {
#endif
int proc_pidinfo(int pid, int flavor, uint64_t arg, void *buffer, int buffersize);
int proc_pidfdinfo(int pid, int fd, int flavor, void *buffer, int buffersize);
int proc_pidpath(int pid, void *buffer, uint32_t buffersize);
int proc_listallpids(void *buffer, int buffersize);
int proc_pid_rusage(int pid, int flavor, void *buffer);
pid_t proc_listchildpids(pid_t ppid, void *buffer, int buffersize);
#ifdef __cplusplus
}
#endif
#endif
