// tests/platform/faults.cpp - the operating system calls behind faults.hpp.
#include "faults.hpp"

#include <utility>

#ifndef _WIN32
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <cerrno>
#include <dlfcn.h>
#include <pthread.h>
#endif

namespace basalt::test {

std::atomic<bool> fail_threads{false};

UnreadableFile::UnreadableFile(std::string path) : path_(std::move(path)) {
#ifndef _WIN32
    active_ = geteuid() != 0 && chmod(path_.c_str(), 0) == 0;
#endif
}

UnreadableFile::~UnreadableFile() {
#ifndef _WIN32
    if (active_) (void) chmod(path_.c_str(), 0600);
#endif
}

#ifdef _WIN32
FewDescriptors::FewDescriptors(int) {}
FewDescriptors::~FewDescriptors() = default;
#else
FewDescriptors::FewDescriptors(int left) {
    rlimit limit{};
    const int next = dup(STDERR_FILENO);   // the lowest descriptor not in use
    if (next < 0 || close(next) != 0 || getrlimit(RLIMIT_NOFILE, &limit) != 0) return;
    was_ = limit.rlim_cur;
    limit.rlim_cur = (rlim_t) (next + left);
    active_ = setrlimit(RLIMIT_NOFILE, &limit) == 0;
}

FewDescriptors::~FewDescriptors() {
    rlimit limit{};
    if (!active_ || getrlimit(RLIMIT_NOFILE, &limit) != 0) return;
    limit.rlim_cur = (rlim_t) was_;
    (void) setrlimit(RLIMIT_NOFILE, &limit);
}
#endif

}  // namespace basalt::test

#ifdef __linux__
// Stands in front of the C library's, which it calls unless `fail_threads` is set.
extern "C" int pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start)(void*), void* arg) noexcept {
    if (basalt::test::fail_threads) return EAGAIN;
    static const auto real = reinterpret_cast<decltype(&pthread_create)>(dlsym(RTLD_NEXT, "pthread_create"));
    return real(thread, attr, start, arg);
}
#endif
