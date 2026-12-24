package main

import (
	"flag"
	"fmt"
)

// countsCmd prints, for each traced block, how many prompt rows and decode
// steps the trace holds, so a block the recording missed shows.
func countsCmd(args []string) error {
	fs := flag.NewFlagSet("counts", flag.ExitOnError)
	mpath := fs.String("m", "", "the model's container")
	fs.Parse(args)
	m, f, err := openModel(*mpath)
	if err != nil {
		return err
	}
	f.Close()
	ss, err := loadSessions(fs.Args(), m, nil)
	if err != nil {
		return err
	}
	for _, s := range ss {
		fmt.Printf("%s:", s.name)
		for li := range m.nBlocks {
			steps := 0
			for _, st := range s.steps {
				if st[li].picks != nil {
					steps++
				}
			}
			fmt.Printf(" %d:%d/%d", li, len(s.prompt[li]), steps)
		}
		fmt.Println()
	}
	return nil
}
