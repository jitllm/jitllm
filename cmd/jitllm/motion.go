package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/format/npz"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// motionCmd is `jitllm motion <model.jlm> <text...>`: the text's motion
// from a motion denoiser's container, written as the publisher's motion
// file -- an .npz of posed_joints, global_rot_mats, local_rot_mats,
// foot_contacts, smooth_root_pos, root_positions and global_root_heading,
// frames first -- at <output>.npz, or with several samples at
// <output>/<name>_NN.npz. Each sample is a motion session, and the samples
// share the denoiser's steps.
func motionCmd(args []string) error {
	fs := flag.NewFlagSet("motion", flag.ExitOnError)
	output := fs.String("output", "output", "the motion file's path without .npz; with several samples, their folder")
	samples := fs.Int("samples", 1, "motions of the text, each of its own seed (seed, seed+1, ...)")
	seconds := fs.Float64("duration", 5, "the motion's length in seconds, at the container's frame rate")
	frames := fs.Int("frames", 0, "the motion's length in frames, in place of -duration")
	seed := fs.Uint("seed", 0, "the first sample's noise seed")
	steps := fs.Int("steps", 0, "denoising steps; 0 is the container's default")
	cfg := fs.String("cfg", "", "the text's and the constraint's guidance weights, as two numbers a,b; empty is the container's")
	heading := fs.Float64("heading", 0, "the first frame's heading, radians about the vertical")
	every := fs.Bool("every-window", false, "denoise every window, not only the free ones")
	dev := fs.String("devices", "auto", "where the blocks run, as run's -devices")
	layers := fs.Int("gpu-layers", -1, "cap the text model's blocks offered to the device; -1 fits as many as the card holds")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	if fs.NArg() < 1 || *samples < 1 {
		return fmt.Errorf("usage: jitllm motion [-output path] [-samples n] [-duration s | -frames n] [-seed n] [-steps n] [-cfg a,b] <model.jlm> <text...>")
	}
	var weights []float32
	if *cfg != "" {
		for _, f := range strings.Split(*cfg, ",") {
			x, err := strconv.ParseFloat(strings.TrimSpace(f), 32)
			if err != nil {
				return fmt.Errorf("-cfg %q: %v", *cfg, err)
			}
			weights = append(weights, float32(x))
		}
	}
	t0 := time.Now()
	mo, eo := loadOpts(nil, 0)
	m, err := model.Open(fs.Arg(0), mo...)
	if err != nil {
		return err
	}
	defer m.Close()
	v := m.Container.Vision()
	if v == nil || v.Motion == nil {
		return fmt.Errorf("%s is not a motion model: its container states no motion denoiser", fs.Arg(0))
	}
	n := *frames
	if n == 0 {
		n = int(math.Round(*seconds * float64(v.Motion.FPS)))
	}
	in, err := engine.NewInstance(m, motionPositions, eo...)
	if err != nil {
		return err
	}
	defer in.Close()
	g, closeDev, devName, err := openDevices(*dev, sched.Mem{}, 0, m.StreamGroups(), 0)
	if err != nil {
		return err
	}
	defer closeDev()
	if g != nil {
		if err := in.SetDeviceLayers(g, *layers); err != nil {
			return err
		}
		defer in.SetDeviceLayers(nil, 0)
		if rd, ok := g.(nn.PictureRowsDevice); ok {
			if err := in.PlaceMotionChain(rd, -1); err != nil {
				return err
			}
			defer in.PlaceMotionChain(rd, 0)
		}
	}
	fmt.Fprintf(os.Stderr, "%s: %d frames at %d fps, on %s, loaded in %v\n", fs.Arg(0), n, v.Motion.FPS, devName, time.Since(t0).Round(time.Millisecond))
	pl := engine.NewPool()
	if err := pl.Serve(in, 0); err != nil {
		return err
	}
	defer pl.Unserve(in)
	req := engine.MotionRequest{Text: strings.Join(fs.Args()[1:], " "), Frames: n, Steps: *steps, CFG: weights,
		Heading: float32(*heading), EveryWindow: *every}
	paths := motionPaths(*output, *samples)
	return makeMotions(context.Background(), pl, in, req, uint32(*seed), paths, os.Stderr)
}

// motionPositions is the most tokens a motion's rendered text runs as.
const motionPositions = 1024

// motionPaths is where each of n samples is written: output.npz for one,
// output/<output's name>_NN.npz for several, as the publisher names them.
func motionPaths(output string, n int) []string {
	if n == 1 {
		return []string{output + ".npz"}
	}
	ps := make([]string, n)
	for i := range ps {
		ps[i] = filepath.Join(output, fmt.Sprintf("%s_%02d.npz", filepath.Base(output), i))
	}
	return ps
}

// makeMotions makes one motion of req a path, sample i under seed+i, each a
// motion session of pl begun together and stepped together on in, the
// steps reported to note, and writes each to its path.
func makeMotions(ctx context.Context, pl *engine.Pool, in *engine.Instance, req engine.MotionRequest, seed uint32, paths []string, note io.Writer) error {
	ss := make([]*engine.Session, len(paths))
	for i := range ss {
		s, err := pl.NewMotionSession()
		if err != nil {
			return err
		}
		defer s.Close()
		r := req
		r.Seed = seed + uint32(i)
		if err := s.BeginMotion(ctx, r); err != nil {
			return err
		}
		ss[i] = s
	}
	t := time.Now()
	for {
		done, total := ss[0].MotionProgress()
		if done == total {
			break
		}
		if err := in.StepMotions(ss); err != nil {
			return err
		}
		done, total = ss[0].MotionProgress()
		fmt.Fprintf(note, "\rstep %d of %d", done, total)
	}
	fmt.Fprintf(note, " in %v\n", time.Since(t).Round(time.Millisecond))
	for i, s := range ss {
		r, err := s.Motion(ctx)
		if err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(paths[i]), 0o755); err != nil {
			return err
		}
		f, err := os.Create(paths[i])
		if err != nil {
			return err
		}
		if err := npz.Write(f, r.Arrays()); err != nil {
			f.Close()
			return err
		}
		if err := f.Close(); err != nil {
			return err
		}
		fmt.Fprintf(note, "%s: %d frames of %d joints\n", paths[i], r.Frames, r.Joints)
	}
	return nil
}
