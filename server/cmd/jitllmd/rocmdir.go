package main

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"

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
