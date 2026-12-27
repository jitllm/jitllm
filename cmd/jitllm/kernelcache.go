package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"github.com/jitllm/jitllm/composer/kcache"
)

// kernelCache is the kernel cache JITLLM_KERNEL_CACHE names, nil for none:
// the kernels this machine's jitllm composed, read by the next process of
// the same build for the same device and model rather than composed again
// (engine.WithKernelCache, gpu.WithKernelCache). "off" keeps nothing;
// unset, jitllm/kernels under the user's cache directory.
// JITLLM_KERNEL_CACHE_SIZE is the bytes it keeps (kcache.DefaultLimit
// unset). A build that names no revision keeps nothing (kcache.ErrUnstamped),
// and says so where the directory was named.
func kernelCache() *kcache.Cache {
	dir := os.Getenv("JITLLM_KERNEL_CACHE")
	named := dir != ""
	switch dir {
	case "off":
		return nil
	case "":
		c, err := os.UserCacheDir()
		if err != nil {
			return nil
		}
		dir = filepath.Join(c, "jitllm", "kernels")
	}
	var opts []kcache.Option
	if v := os.Getenv("JITLLM_KERNEL_CACHE_SIZE"); v != "" {
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil || n <= 0 {
			fmt.Fprintf(os.Stderr, "jitllm: JITLLM_KERNEL_CACHE_SIZE=%q is not a count of bytes; kernels are not kept\n", v)
			return nil
		}
		opts = append(opts, kcache.WithLimit(n))
	}
	c, err := kcache.Open(dir, opts...)
	if err != nil {
		if named {
			fmt.Fprintf(os.Stderr, "jitllm: the kernel cache in %s: %v; kernels are not kept\n", dir, err)
		}
		return nil
	}
	return c
}
