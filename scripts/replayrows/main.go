// Command replayrows runs a prompt through a model on the CPU, a token at a
// time, and writes the rows each block reads: the embedding row for the first
// block and every block's output for the next. composer's
// TestComposedGPUFormsHoldRealRows replays them through every form the
// composer can pick for the model's projections.
//
//	go run ./scripts/replayrows -model M.jlm -out M.gguf.rows
//
// The file is "JRPL", then blocks, positions and width as little-endian
// uint32, then each block's positions rows of width float32.
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"os"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/model"
)

// text is prose and code, so the rows hold both kinds of token.
const text = "The city grew along the river, and every spring the water rose until the " +
	"bridges were islands. Merchants kept their ledgers on the upper floors.\n\n" +
	"```go\nfunc merge(a, b []int) []int {\n\tout := make([]int, 0, len(a)+len(b))\n" +
	"\tfor len(a) > 0 && len(b) > 0 {\n\t\tif a[0] <= b[0] {\n\t\t\tout = append(out, a[0])\n" +
	"\t\t\ta = a[1:]\n\t\t} else {\n\t\t\tout = append(out, b[0])\n\t\t\tb = b[1:]\n\t\t}\n\t}\n" +
	"\treturn append(append(out, a...), b...)\n}\n```\n\n" +
	"A clerk named Aldis counted barrels of salt, wool, and dried fish, and wrote the " +
	"totals in a small hand that nobody else could read. In 1847 the tolls rose to 3.5%."

func main() {
	path := flag.String("model", "", "the converted model (.jlm)")
	out := flag.String("out", "", "the file to write")
	n := flag.Int("n", 64, "positions to run")
	flag.Parse()
	if *path == "" || *out == "" {
		fmt.Fprintln(os.Stderr, "usage: replayrows -model M.jlm -out FILE [-n 64]")
		os.Exit(2)
	}
	if err := run(*path, *out, *n); err != nil {
		fmt.Fprintln(os.Stderr, "replayrows:", err)
		os.Exit(1)
	}
}

func run(path, out string, n int) error {
	m, err := model.Open(path)
	if err != nil {
		return err
	}
	defer m.Close()
	if m.Vocab == nil {
		return fmt.Errorf("%s has no vocabulary to encode the prompt with", path)
	}
	ids := m.Vocab.Encode(text, true)
	if len(ids) < n {
		return fmt.Errorf("the prompt is %d tokens, fewer than %d", len(ids), n)
	}
	blocks := m.Cfg.NLayer
	rows := make([][]float32, blocks)
	width := 0
	keep := func(b int, v []float32) {
		if b < 0 || b >= blocks {
			return
		}
		if width == 0 {
			width = len(v)
		}
		rows[b] = append(rows[b], v...)
	}
	in, err := engine.NewInstance(m, n+16, engine.WithDevices("cpu"), engine.WithTrace(func(layer int, name string, v []float32) {
		switch name {
		case "embd":
			keep(0, v)
		case "ffn_resid":
			keep(layer+1, v)
		}
	}))
	if err != nil {
		return err
	}
	defer in.Close()
	for _, id := range ids[:n] {
		if _, err := in.Forward(id); err != nil {
			return err
		}
	}
	for b, r := range rows {
		if len(r) != n*width {
			return fmt.Errorf("block %d read %d values, want %d positions of %d", b, len(r), n, width)
		}
	}
	f, err := os.Create(out)
	if err != nil {
		return err
	}
	head := []uint32{binary.LittleEndian.Uint32([]byte("JRPL")), uint32(blocks), uint32(n), uint32(width)}
	buf := make([]byte, 0, 16+4*blocks*n*width)
	for _, v := range head {
		buf = binary.LittleEndian.AppendUint32(buf, v)
	}
	for _, r := range rows {
		for _, v := range r {
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
		}
	}
	if _, err := f.Write(buf); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
