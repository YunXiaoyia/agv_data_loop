#define _GNU_SOURCE
#include <dlfcn.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int (*orig_setsockopt)(int sockfd, int level, int optname,
                              const void *optval, socklen_t optlen) = NULL;

static void __attribute__((constructor)) init_hook(void) {
    orig_setsockopt = dlsym(RTLD_NEXT, "setsockopt");
}

int setsockopt(int sockfd, int level, int optname,
               const void *optval, socklen_t optlen) {
    if (!orig_setsockopt) orig_setsockopt = dlsym(RTLD_NEXT, "setsockopt");
    int target_size = 16 * 1024 * 1024;
    if (level == SOL_SOCKET && (optname == SO_RCVBUF || optname == SO_SNDBUF)) {
        int requested = 0;
        if (optval && optlen >= sizeof(int)) memcpy(&requested, optval, sizeof(int));
        int ret = orig_setsockopt(sockfd, level, optname, &target_size, sizeof(target_size));
        int actual = 0; socklen_t actual_len = sizeof(actual);
        getsockopt(sockfd, level, optname, &actual, &actual_len);
        const char *name = (optname == SO_RCVBUF) ? "SO_RCVBUF" : "SO_SNDBUF";
        fprintf(stderr, "[socket_hook] %s requested=%d target=%d actual=%d\n", name, requested, target_size, actual);
        return ret;
    }
    return orig_setsockopt(sockfd, level, optname, optval, optlen);
}
