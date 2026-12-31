// tests/platform/faults.hpp - operating system failures a test can ask for. Where one is not available its `active()` is
// false and nothing changes.
#pragma once

#include <atomic>
#include <string>

namespace basalt::test {

/// While set, no thread can be started (glibc only).
extern std::atomic<bool> fail_threads;

/// While it lives, the process can open `left` more files.
class FewDescriptors {
    unsigned long long was_ = 0;
    bool active_ = false;

public:
    explicit FewDescriptors(int left);
    ~FewDescriptors();
    FewDescriptors(const FewDescriptors&) = delete;
    FewDescriptors& operator=(const FewDescriptors&) = delete;
    bool active() const { return active_; }
};

/// While it lives, the file cannot be opened. Not active for a user whom permissions do not stop.
class UnreadableFile {
    std::string path_;
    bool active_ = false;

public:
    explicit UnreadableFile(std::string path);
    ~UnreadableFile();
    UnreadableFile(const UnreadableFile&) = delete;
    UnreadableFile& operator=(const UnreadableFile&) = delete;
    bool active() const { return active_; }
};

}  // namespace basalt::test
