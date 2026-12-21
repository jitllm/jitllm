// readsderive prints, for every container given, what each of its
// input-reading runs states: the label beside the statement's own fields, so
// the claim that the label is derivable from the statement is measured rather
// than asserted, and so a run whose geometry does not add up can be read.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/jitllm/jitllm/format/jlm"
)

func derived(r jlm.BlockRun) jlm.Reads {
	t := r.Stated
	switch {
	case t == nil:
		return jlm.ReadsNothing
	case t.Geometry != nil:
		return jlm.ReadsPixels
	case t.MostSamples != 0:
		return jlm.ReadsSamples
	case t.Asks != nil:
		return jlm.ReadsRows
	}
	return jlm.ReadsNothing
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "readsderive <.jlm or dir>...")
		os.Exit(2)
	}
	var paths []string
	for _, d := range os.Args[1:] {
		if fi, err := os.Stat(d); err == nil && fi.IsDir() {
			m, _ := filepath.Glob(filepath.Join(d, "*.jlm"))
			paths = append(paths, m...)
			continue
		}
		paths = append(paths, d)
	}
	sort.Strings(paths)
	bad, runs, read := 0, 0, 0
	for _, p := range paths {
		f, err := jlm.Open(p)
		if err != nil {
			fmt.Printf("%-44s SKIP %v\n", filepath.Base(p), err)
			continue
		}
		read++
		for i, r := range f.BlockRuns() {
			if r.Use != jlm.UseReads {
				continue
			}
			runs++
			d, mark := derived(r), ""
			if d != r.Reads {
				mark, bad = " <= VIOLATION", bad+1
			}
			t := r.Stated
			fmt.Printf("%-44s run %d: label %v / statement %v%s\n", filepath.Base(p), i, r.Reads, d, mark)
			if t == nil {
				fmt.Printf("%-44s        (no statement)\n", "")
				continue
			}
			sh := "nil"
			if t.Shape != nil {
				sh = fmt.Sprintf("patch=%d merge=%d window=%d lead=%d tail=%d", t.Shape.Patch, t.Shape.Merge, t.Shape.Window, t.Shape.Lead, t.Shape.Tail)
			}
			fmt.Printf("%-44s        Side=%d Shape{%s} Chain=%d Geometry=%v Rate=%d MostSamples=%d Asks=%v\n",
				"", t.Side, sh, len(t.Chain), t.Geometry != nil, t.Rate, t.MostSamples, t.Asks != nil)
			if t.Geometry != nil {
				b := t.Geometry.Bounds
				fmt.Printf("%-44s        Bounds{unit=%d maxPatches=%d maxPix=%d}\n", "", b.Unit, b.MaxPatches, b.MaxPix)
			}
		}
		f.Close()
	}
	fmt.Printf("\n%d containers read, %d input-reading runs, %d labels the statement does not reach\n", read, runs, bad)
	if bad > 0 {
		os.Exit(1)
	}
}
