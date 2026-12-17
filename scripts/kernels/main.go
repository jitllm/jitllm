// Command kernels composes a model's kernels for a target described by its
// architecture, with no device of it on the machine, keeps them as goldens,
// and reads what the API's own compiler makes of them -- beside kernels
// from anywhere else, given by path:
//
//	go run ./scripts/kernels gen -target ptx:sm_120 -units 188 -out DIR model.jlm
//	go run ./scripts/kernels analyse DIR
//	go run ./scripts/kernels compare -arch sm_120 [-ours RE] [-theirs RE] DIR FILE.cu|.ptx|.cubin|LIBRARY ...
//	go run ./scripts/kernels gen -device cuda:0 -out REAL model.jlm; kernels agree DIR REAL
//
// gen opens the model on a backend.Offline device of the target, places
// every block and the head on it through the engine's own placement, runs a
// prompt and a few tokens on buffers that hold nothing, and writes each
// kernel the device was asked to compile as its API's code, with what the
// tokens launched of it (index.json), and each form the device holds with
// the asks it serves, its kernels and their launches (forms.json): a kernel
// that never launches is traced to its form there. The architecture's
// figures are backend/archs.json's; a part's units, L2 and memory are flags.
//
// analyse and compare compile each kernel with the CUDA toolkit (ptxas,
// cuobjdump; nvcc for a .cu, with -nvcc passed through), or take its
// architecture's code from a library or program built with the toolkit, and
// report its
// registers, local and shared memory, occupancy and machine instructions by
// class, the same reading for both sides.
//
// agree is the check that an offline target stands for its hardware: gen
// -device runs the same placement, prompt and tokens on a real device, and
// agree requires both to have compiled the same kernels, as often, to the
// same registers, stack, shared memory and occupancy.
package main

import (
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "gen":
		err = gen(os.Args[2:])
	case "analyse", "analyze":
		err = analyse(os.Args[2:])
	case "compare":
		err = compare(os.Args[2:])
	case "agree":
		err = agree(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "kernels:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: kernels gen|analyse|compare|agree ... (go doc ./scripts/kernels)")
	os.Exit(2)
}
