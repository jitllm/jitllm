package jlm

import "fmt"

// A motion denoiser: a text-to-motion diffusion model's two-stage
// transformer (Kimodo's TwostageDenoiser), the container's text model its
// text encoder. Its record rides the Vision record's tail, opened by its own
// tag, so a container with no motion is the bytes it was; its blocks follow
// the vision and audio blocks in the tower's page array -- motion block j is
// tower block Vision.NLayer + Audio.NLayer + j.
//
// A step runs the denoiser over windows of rows, one for each guidance
// branch (Windows), each window TextRows text rows, a timestep row, a
// heading row and a row a frame: the entry builds them from the step's
// input (the noisy motion, the pooled text feature, the first heading and
// the guidance weights, the picture table's words), the root stage's
// NLayer blocks run, the body stage's NLayer blocks after them (the first
// converting the root's prediction to its local form), and the head
// combines the branches and takes the sampler's step. Readout is the
// motion of the last step's result: one row a frame, MotionOutputs' arrays
// side by side.
type Motion struct {
	NLayer, NEmbd, NHead, NFFN uint32
	Eps                        float32
	TextWidth, TextRows        uint32 // the pooled text feature's width; the text rows a window
	Dim, RootDim, LocalDim     uint32 // a frame's features; its global root's; its local root's
	Joints, FPS, MaxFrames     uint32
	// Steps is the base schedule's steps and DefaultSteps the sampler's
	// unless the call says; CFG the guidance weights, text then constraint.
	Steps, DefaultSteps uint32
	CFG                 [2]float32
	// Windows is the guidance branches a step runs, a window each: the
	// text's, the constraint's and the unconditioned. FreeWindows is the
	// windows a step with no constraint runs: its constraint branch is then
	// the unconditioned one, which it runs once. The head reads the text's
	// branch from the first window, the constraint's from the second and
	// the unconditioned from the last.
	Windows, FreeWindows uint32
	// Parents is each joint's parent, the root its own.
	Parents []int32
	Tower   *Tower
	Readout Program
	// Noise is the sampler's starting noise, MaxFrames rows of Dim drawn
	// under the counter the step input's words hold past the guidance
	// weights (the seed, then the draw); none in a container written
	// before it was stated, whose motions take the caller's noise.
	Noise Program
}

// NoiseWords is where a motion's step input holds the noise's counter: the
// seed at word NoiseWords(), the draw at the word after it.
func (m *Motion) NoiseWords() int { return int(m.MaxFrames*m.Dim+m.TextWidth) + 3 }

// MotionTemplate names the vocabulary's template a motion's prompt is
// rendered through, the caller's text as text, before the text model reads
// it.
const MotionTemplate = "motion"

// motionTag opens the motion record in the vision section's tail, and
// motionNoiseTag its noise program after its readout: a record with no
// noise is the bytes it was.
const (
	motionTag      = 0x7fc00003
	motionNoiseTag = 0x7fc00013
)

// MotionBlocks is the motion denoiser's blocks: both stages'.
func (m *Motion) MotionBlocks() int { return 2 * int(m.NLayer) }

// MotionOutput is one of the arrays a motion's readout row holds, in this
// order, each its width a frame.
type MotionOutput uint8

const (
	MotionSmoothRoot   MotionOutput = iota // the smoothed root's position, 3
	MotionHeading                          // the global root's heading as cos, sin: 2
	MotionFootContacts                     // each foot contact, 1 or 0: 4
	MotionGlobalRots                       // each joint's global rotation, row-major: 9 a joint
	MotionLocalRots                        // each joint's rotation in its parent's frame: 9 a joint
	MotionPosedJoints                      // each joint's position: 3 a joint
	MotionRootPosition                     // the root joint's position: 3
	MotionOutputs
)

// Name is the output's array name in a motion file: posed_joints,
// global_rot_mats, local_rot_mats, foot_contacts, smooth_root_pos,
// root_positions, global_root_heading.
func (o MotionOutput) Name() string {
	switch o {
	case MotionSmoothRoot:
		return "smooth_root_pos"
	case MotionHeading:
		return "global_root_heading"
	case MotionFootContacts:
		return "foot_contacts"
	case MotionGlobalRots:
		return "global_rot_mats"
	case MotionLocalRots:
		return "local_rot_mats"
	case MotionPosedJoints:
		return "posed_joints"
	case MotionRootPosition:
		return "root_positions"
	}
	return ""
}

// Shape is the output's shape a frame at j joints.
func (o MotionOutput) Shape(j int) []int {
	switch o {
	case MotionGlobalRots, MotionLocalRots:
		return []int{j, 3, 3}
	case MotionPosedJoints:
		return []int{j, 3}
	}
	return []int{o.Width(j)}
}

// Width is the output's elements a frame at j joints.
func (o MotionOutput) Width(j int) int {
	switch o {
	case MotionSmoothRoot, MotionRootPosition:
		return 3
	case MotionHeading:
		return 2
	case MotionFootContacts:
		return 4
	case MotionGlobalRots, MotionLocalRots:
		return 9 * j
	case MotionPosedJoints:
		return 3 * j
	}
	return 0
}

// Offset is where the output starts in a readout row at j joints.
func (o MotionOutput) Offset(j int) int {
	n := 0
	for k := MotionOutput(0); k < o; k++ {
		n += k.Width(j)
	}
	return n
}

// The motion denoiser's roles. A block's are stored at its tower block's
// index; the seam's (the root stage's output and the body stage's local
// root input) at the body stage's first block's; the rest in the dense
// region, the root stage's and the body stage's each a role of its own.
const (
	RoleMQ      Role = 1100
	RoleMQB     Role = 1101
	RoleMK      Role = 1102
	RoleMKB     Role = 1103
	RoleMV      Role = 1104
	RoleMVB     Role = 1105
	RoleMOut    Role = 1106
	RoleMOutB   Role = 1107
	RoleMUp     Role = 1108
	RoleMUpB    Role = 1109
	RoleMDown   Role = 1110
	RoleMDownB  Role = 1111
	RoleMNorm1  Role = 1112
	RoleMNorm1B Role = 1113
	RoleMNorm2  Role = 1114
	RoleMNorm2B Role = 1115

	// The seam: the root stage's output linear, the global root's stats
	// (the std with its epsilon), the local root's, and the body stage's
	// input linear's local root columns.
	RoleMRootOut   Role = 1116
	RoleMRootOutB  Role = 1117
	RoleMRootMean  Role = 1118
	RoleMRootStd   Role = 1119
	RoleMLocalMean Role = 1120
	RoleMLocalStd  Role = 1121
	RoleMLocalIn   Role = 1122

	// Each stage's entry: the text feature's linear, the timestep's two,
	// the heading's, and the input linear's motion columns (the body's past
	// the global root); the body stage's output linear.
	RoleMRText   Role = 1130
	RoleMRTextB  Role = 1131
	RoleMRTime1  Role = 1132
	RoleMRTime1B Role = 1133
	RoleMRTime2  Role = 1134
	RoleMRTime2B Role = 1135
	RoleMRHead   Role = 1136
	RoleMRHeadB  Role = 1137
	RoleMRIn     Role = 1138
	RoleMRInB    Role = 1139
	RoleMBText   Role = 1140
	RoleMBTextB  Role = 1141
	RoleMBTime1  Role = 1142
	RoleMBTime1B Role = 1143
	RoleMBTime2  Role = 1144
	RoleMBTime2B Role = 1145
	RoleMBHead   Role = 1146
	RoleMBHeadB  Role = 1147
	RoleMBIn     Role = 1148
	RoleMBInB    Role = 1149
	RoleMBOut    Role = 1150
	RoleMBOutB   Role = 1151

	// The tables, F32: the sinusoidal positions (a row a position), the
	// schedule (row 0 one, row 1+t the base schedule's cumulative alpha at
	// t), a frame's stats (the global root's then the body's; the std with
	// its epsilon) and each joint's rest offset from its parent.
	RoleMPos      Role = 1160
	RoleMSchedule Role = 1161
	RoleMMean     Role = 1162
	RoleMStd      Role = 1163
	RoleMBones    Role = 1164
)

func motionRoleName(r Role) (string, bool) {
	switch r {
	case RoleMQ:
		return "m.attn_q", true
	case RoleMQB:
		return "m.attn_q.bias", true
	case RoleMK:
		return "m.attn_k", true
	case RoleMKB:
		return "m.attn_k.bias", true
	case RoleMV:
		return "m.attn_v", true
	case RoleMVB:
		return "m.attn_v.bias", true
	case RoleMOut:
		return "m.attn_out", true
	case RoleMOutB:
		return "m.attn_out.bias", true
	case RoleMUp:
		return "m.ffn_up", true
	case RoleMUpB:
		return "m.ffn_up.bias", true
	case RoleMDown:
		return "m.ffn_down", true
	case RoleMDownB:
		return "m.ffn_down.bias", true
	case RoleMNorm1:
		return "m.norm1", true
	case RoleMNorm1B:
		return "m.norm1.bias", true
	case RoleMNorm2:
		return "m.norm2", true
	case RoleMNorm2B:
		return "m.norm2.bias", true
	case RoleMRootOut:
		return "m.root_out", true
	case RoleMRootOutB:
		return "m.root_out.bias", true
	case RoleMRootMean:
		return "m.root_mean", true
	case RoleMRootStd:
		return "m.root_std", true
	case RoleMLocalMean:
		return "m.local_mean", true
	case RoleMLocalStd:
		return "m.local_std", true
	case RoleMLocalIn:
		return "m.local_in", true
	case RoleMRText:
		return "m.root.text", true
	case RoleMRTextB:
		return "m.root.text.bias", true
	case RoleMRTime1:
		return "m.root.time1", true
	case RoleMRTime1B:
		return "m.root.time1.bias", true
	case RoleMRTime2:
		return "m.root.time2", true
	case RoleMRTime2B:
		return "m.root.time2.bias", true
	case RoleMRHead:
		return "m.root.heading", true
	case RoleMRHeadB:
		return "m.root.heading.bias", true
	case RoleMRIn:
		return "m.root.in", true
	case RoleMRInB:
		return "m.root.in.bias", true
	case RoleMBText:
		return "m.body.text", true
	case RoleMBTextB:
		return "m.body.text.bias", true
	case RoleMBTime1:
		return "m.body.time1", true
	case RoleMBTime1B:
		return "m.body.time1.bias", true
	case RoleMBTime2:
		return "m.body.time2", true
	case RoleMBTime2B:
		return "m.body.time2.bias", true
	case RoleMBHead:
		return "m.body.heading", true
	case RoleMBHeadB:
		return "m.body.heading.bias", true
	case RoleMBIn:
		return "m.body.in", true
	case RoleMBInB:
		return "m.body.in.bias", true
	case RoleMBOut:
		return "m.body.out", true
	case RoleMBOutB:
		return "m.body.out.bias", true
	case RoleMPos:
		return "m.pos", true
	case RoleMSchedule:
		return "m.schedule", true
	case RoleMMean:
		return "m.mean", true
	case RoleMStd:
		return "m.std", true
	case RoleMBones:
		return "m.bones", true
	}
	return "", false
}

func motionRole(r Role) bool {
	_, ok := motionRoleName(r)
	return ok
}

// motionMatrix is the motion roles a program multiplies by, every one F32
// as the publisher's checkpoint holds it; the rest are vectors and tables.
func motionMatrix(r Role) bool {
	switch r {
	case RoleMQ, RoleMK, RoleMV, RoleMOut, RoleMUp, RoleMDown, RoleMRootOut, RoleMLocalIn,
		RoleMRText, RoleMRTime1, RoleMRTime2, RoleMRHead, RoleMRIn,
		RoleMBText, RoleMBTime1, RoleMBTime2, RoleMBHead, RoleMBIn, RoleMBOut:
		return true
	}
	return false
}

// motionExpanded is Role.Expanded for the motion roles: the vectors.
func motionExpanded(r Role) bool {
	return motionRole(r) && !motionMatrix(r) && r != RoleMPos && r != RoleMSchedule
}

func encodeMotion(w *wbuf, m *Motion) {
	w.u32(motionTag)
	for _, x := range []uint32{m.NLayer, m.NEmbd, m.NHead, m.NFFN, m.TextWidth, m.TextRows, m.Dim, m.RootDim, m.LocalDim,
		m.Joints, m.FPS, m.MaxFrames, m.Steps, m.DefaultSteps, m.Windows, m.FreeWindows} {
		w.u32(x)
	}
	w.f32(m.Eps)
	w.f32(m.CFG[0])
	w.f32(m.CFG[1])
	w.u32(uint32(len(m.Parents)))
	for _, p := range m.Parents {
		w.i32(p)
	}
	encodeTower(w, m.Tower)
	encodeProgram(w, &m.Readout)
	if len(m.Noise.Ops) > 0 {
		w.u32(motionNoiseTag)
		encodeProgram(w, &m.Noise)
	}
}

func decodeMotion(r *rbuf) *Motion {
	r.u32()
	m := &Motion{}
	for _, p := range []*uint32{&m.NLayer, &m.NEmbd, &m.NHead, &m.NFFN, &m.TextWidth, &m.TextRows, &m.Dim, &m.RootDim, &m.LocalDim,
		&m.Joints, &m.FPS, &m.MaxFrames, &m.Steps, &m.DefaultSteps, &m.Windows, &m.FreeWindows} {
		*p = r.u32()
	}
	m.Eps = r.f32()
	m.CFG[0], m.CFG[1] = r.f32(), r.f32()
	n := r.count(4)
	m.Parents = make([]int32, n)
	for i := range m.Parents {
		m.Parents[i] = r.i32()
	}
	m.Tower = decodeTower(r)
	decodeProgram(r, &m.Readout)
	if r.err == nil && len(r.b) > 0 && tailTag(r) == motionNoiseTag {
		r.u32()
		decodeProgram(r, &m.Noise)
	}
	return m
}

// Valid checks the record's geometry and its programs.
func (m *Motion) Valid() error {
	switch {
	case m.NLayer == 0 || m.NEmbd == 0 || m.NHead == 0 || m.NEmbd%m.NHead != 0 || m.NFFN == 0 || !(m.Eps > 0):
		return fmt.Errorf("jlm: a motion denoiser of %d blocks a stage %d wide in %d heads, FFN %d, epsilon %v",
			m.NLayer, m.NEmbd, m.NHead, m.NFFN, m.Eps)
	case m.TextWidth == 0 || m.TextRows == 0 || m.Dim == 0 || m.RootDim == 0 || m.LocalDim == 0 || m.RootDim >= m.Dim:
		return fmt.Errorf("jlm: a motion denoiser reading a text feature %d wide in %d rows, frames of %d features, a root of %d and %d",
			m.TextWidth, m.TextRows, m.Dim, m.RootDim, m.LocalDim)
	case m.Joints == 0 || int(m.Joints) != len(m.Parents) || m.FPS == 0 || m.MaxFrames == 0 || m.Steps == 0 ||
		m.DefaultSteps == 0 || m.DefaultSteps > m.Steps:
		return fmt.Errorf("jlm: a motion of %d joints (%d parents) at %d fps, at most %d frames, %d steps of %d",
			m.Joints, len(m.Parents), m.FPS, m.MaxFrames, m.DefaultSteps, m.Steps)
	case m.FreeWindows < 2 || m.FreeWindows > m.Windows:
		return fmt.Errorf("jlm: a motion denoiser of %d guidance windows, %d with no constraint", m.Windows, m.FreeWindows)
	case m.Tower == nil || len(m.Tower.Chain) != m.MotionBlocks():
		return fmt.Errorf("jlm: a motion denoiser of %d blocks states no chained tower of them", m.MotionBlocks())
	}
	for j, p := range m.Parents {
		if p < 0 || int(p) >= len(m.Parents) || int(p) >= j && j != int(p) {
			return fmt.Errorf("jlm: joint %d's parent is %d", j, p)
		}
	}
	if err := m.Tower.Valid(); err != nil {
		return fmt.Errorf("jlm: the motion denoiser: %w", err)
	}
	if err := m.Readout.valid("readout"); err != nil {
		return fmt.Errorf("jlm: the motion denoiser: %w", err)
	}
	if len(m.Noise.Ops) > 0 {
		if err := m.Noise.valid("noise"); err != nil {
			return fmt.Errorf("jlm: the motion denoiser: %w", err)
		}
	}
	return nil
}
