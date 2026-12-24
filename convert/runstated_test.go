package convert

import "github.com/jitllm/jitllm/format/jlm"

// What a converted container says about a run of its blocks, asked of the run
// itself. Until version 36 these came from a record named for one kind of
// input; a container holds no such record now.

func statedFor(f *jlm.File, r jlm.Reads) *jlm.Statement {
	for _, run := range f.BlockRuns() {
		if run.Use == jlm.UseReads && run.Decodes() == r {
			return run.Stated
		}
	}
	return nil
}

func runFor(f *jlm.File, r jlm.Reads) jlm.BlockRun {
	for _, run := range f.BlockRuns() {
		if run.Use == jlm.UseReads && run.Decodes() == r {
			return run
		}
	}
	return jlm.BlockRun{}
}

func blocksFor(f *jlm.File, r jlm.Reads) uint32 { return runFor(f, r).Blocks }
func embdFor(f *jlm.File, r jlm.Reads) uint32   { return runFor(f, r).NEmbd }
func outFor(f *jlm.File, r jlm.Reads) uint32    { return runFor(f, r).Out }

// tableFor is the one table of graphs the run that reads r carries: every
// program it runs, which is where the entry, the head, the readout, a video's
// own entry, the blocks' graphs and the taps' all live.
func tableFor(f *jlm.File, r jlm.Reads) *jlm.BlockGraphs {
	return runFor(f, r).Graphs
}
