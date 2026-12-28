package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"os"
)

// callsCmd prints, for each block of a trace, how many calls it made and
// how many rows they carried, by the call's step flag.
func callsCmd(args []string) error {
	fs := flag.NewFlagSet("calls", flag.ExitOnError)
	fs.Parse(args)
	for _, path := range fs.Args() {
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		br := bufio.NewReaderSize(f, 1<<20)
		type tally struct{ calls, rows, widest [2]int }
		byBlock := map[int]*tally{}
		var rec record
		for {
			if err := readRecord(br, &rec); err != nil {
				if err == io.EOF {
					break
				}
				f.Close()
				return err
			}
			t := byBlock[rec.li]
			if t == nil {
				t = &tally{}
				byBlock[rec.li] = t
			}
			i := 0
			if rec.step {
				i = 1
			}
			t.calls[i]++
			t.rows[i] += rec.n
			t.widest[i] = max(t.widest[i], rec.n)
		}
		f.Close()
		fmt.Printf("%s: block: batched calls/rows/widest, single calls/rows/widest\n", path)
		for li := 0; li < 64; li++ {
			if t := byBlock[li]; t != nil {
				fmt.Printf("  %2d: %d/%d/%d  %d/%d/%d\n", li, t.calls[0], t.rows[0], t.widest[0], t.calls[1], t.rows[1], t.widest[1])
			}
		}
	}
	return nil
}
