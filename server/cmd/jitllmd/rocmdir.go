package main

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"

	"github.com/jitllm/jitllm/composer/kcache"
	"github.com/jitllm/jitllm/engine/tune"
)

// rocmDir is the ROCm library directory to name to the device tier, or "" for
// its default search: JITLLM_ROCM, else on Windows the HIP SDK's bin directory
// under HIP_PATH, which the SDK's installer sets. backend/hip reads no
// environment, so this is where both are read.
func rocmDir() string {
	if v := os.Getenv("JITLLM_ROCM"); v != "" {
		return v
	}
	if runtime.GOOS == "windows" {
		if v := os.Getenv("HIP_PATH"); v != "" {
			return filepath.Join(v, "bin")
		}
	}
	return ""
}

// tuneDir is the tune store's directory by default: JITLLM_TUNE_STORE, else
// jitllm under the user's cache directory, "off" where there is none.
func tuneDir() string {
	if v := os.Getenv("JITLLM_TUNE_STORE"); v != "" {
		return v
	}
	if c, err := os.UserCacheDir(); err == nil {
		return filepath.Join(c, "jitllm")
	}
	return "off"
}

// openTuneStore is the tune store in dir, nil for "off" or one that cannot
// be made, which keeps nothing.
func openTuneStore(dir string) *tune.Store {
	if dir == "off" || dir == "" {
		return nil
	}
	s, err := tune.Open(dir, tune.WithLog(os.Stderr))
	if err != nil {
		fmt.Fprintf(os.Stderr, "jitllmd: the tune store in %s: %v; nothing is kept\n", dir, err)
		return nil
	}
	return s
}

// kernelDir is the kernel cache's directory by default: JITLLM_KERNEL_CACHE,
// else jitllm/kernels under the user's cache directory, "off" where there is
// none.
func kernelDir() string {
	if v := os.Getenv("JITLLM_KERNEL_CACHE"); v != "" {
		return v
	}
	if c, err := os.UserCacheDir(); err == nil {
		return filepath.Join(c, "jitllm", "kernels")
	}
	return "off"
}

// openKernelCache is the kernel cache in dir keeping limit bytes, nil for
// "off" or one that cannot be made, which keeps nothing: a build that names
// no revision keeps nothing (kcache.ErrUnstamped), and says so.
func openKernelCache(dir string, limit int64) *kcache.Cache {
	if dir == "off" || dir == "" {
		return nil
	}
	c, err := kcache.Open(dir, kcache.WithLimit(limit))
	if err != nil {
		fmt.Fprintf(os.Stderr, "jitllmd: the kernel cache in %s: %v; kernels are not kept\n", dir, err)
		return nil
	}
	return c
}
