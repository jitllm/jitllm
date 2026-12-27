package main

import (
	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/probe"
)

// deviceReadWall measures the first CUDA device's read bandwidth in this
// process, over a working set of mib MiB: the denominator of a decode row's
// "fraction of the wall" (RULE 1), taken beside the row rather than carried
// from another session (probe.ReadRate), in GB/s. It opens that device alone:
// a CUDA row has no other backend's device to reach.
func deviceReadWall(mib, rounds int) (float64, string, error) {
	d, err := backend.OpenCUDA(0)
	if err != nil {
		return 0, "", err
	}
	defer d.Close()
	rate, err := probe.ReadRate(d, int64(mib)<<20, rounds)
	return rate / 1e9, d.Name(), err
}
