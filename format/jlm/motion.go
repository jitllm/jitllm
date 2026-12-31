package jlm

// StepPromptTemplate names the vocabulary's template a motion's prompt is
// rendered through, the caller's text as text, before the text model reads
// it.
const StepPromptTemplate = "motion"

// RowArray is one of the arrays a motion's readout row holds, in this
// order, each its width a frame.
type RowArray uint8

const (
	MotionSmoothRoot   RowArray = iota // the smoothed root's position, 3
	MotionHeading                      // the global root's heading as cos, sin: 2
	MotionFootContacts                 // each foot contact, 1 or 0: 4
	MotionGlobalRots                   // each joint's global rotation, row-major: 9 a joint
	MotionLocalRots                    // each joint's rotation in its parent's frame: 9 a joint
	MotionPosedJoints                  // each joint's position: 3 a joint
	MotionRootPosition                 // the root joint's position: 3
	RowArrays
)

// Width is the output's elements a frame at j joints.
func (o RowArray) Width(j int) int {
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
func (o RowArray) Offset(j int) int {
	n := 0
	for k := RowArray(0); k < o; k++ {
		n += k.Width(j)
	}
	return n
}

// The motion denoiser's roles. A block's are stored at its tower block's
// index; the seam's (the root stage's output and the body stage's local
// root input) at the body stage's first block's; the rest in the dense
// region, the root stage's and the body stage's each a role of its own.
const (

	// The seam: the root stage's output linear, the global root's stats
	// (the std with its epsilon), the local root's, and the body stage's
	// input linear's local root columns.
	RoleRootOut     Role = 1116
	RoleRootOutBias Role = 1117
	RoleRootMean    Role = 1118
	RoleRootStd     Role = 1119
	RoleLocalMean   Role = 1120
	RoleLocalStd    Role = 1121
	RoleLocalIn     Role = 1122

	// Each stage's entry: the text feature's linear, the timestep's two,
	// the heading's, and the input linear's motion columns (the body's past
	// the global root); the body stage's output linear.
	RoleRootText        Role = 1130
	RoleRootTextBias    Role = 1131
	RoleRootTime1       Role = 1132
	RoleRootTime1Bias   Role = 1133
	RoleRootTime2       Role = 1134
	RoleRootTime2Bias   Role = 1135
	RoleRootHeading     Role = 1136
	RoleRootHeadingBias Role = 1137
	RoleRootIn          Role = 1138
	RoleRootInBias      Role = 1139
	RoleBodyText        Role = 1140
	RoleBodyTextBias    Role = 1141
	RoleBodyTime1       Role = 1142
	RoleBodyTime1Bias   Role = 1143
	RoleBodyTime2       Role = 1144
	RoleBodyTime2Bias   Role = 1145
	RoleBodyHeading     Role = 1146
	RoleBodyHeadingBias Role = 1147
	RoleBodyIn          Role = 1148
	RoleBodyInBias      Role = 1149
	RoleBodyOut         Role = 1150
	RoleBodyOutBias     Role = 1151

	// The tables, F32: the sinusoidal positions (a row a position), the
	// schedule (row 0 one, row 1+t the base schedule's cumulative alpha at
	// t), a frame's stats (the global root's then the body's; the std with
	// its epsilon) and each joint's rest offset from its parent.
	RoleFramePos      Role = 1160
	RoleNoiseSchedule Role = 1161
	RoleFrameMean     Role = 1162
	RoleFrameStd      Role = 1163
	RoleBones         Role = 1164
)

func motionRoleName(r Role) (string, bool) {
	switch r {
	case RoleRootOut:
		return "m.root_out", true
	case RoleRootOutBias:
		return "m.root_out.bias", true
	case RoleRootMean:
		return "m.root_mean", true
	case RoleRootStd:
		return "m.root_std", true
	case RoleLocalMean:
		return "m.local_mean", true
	case RoleLocalStd:
		return "m.local_std", true
	case RoleLocalIn:
		return "m.local_in", true
	case RoleRootText:
		return "m.root.text", true
	case RoleRootTextBias:
		return "m.root.text.bias", true
	case RoleRootTime1:
		return "m.root.time1", true
	case RoleRootTime1Bias:
		return "m.root.time1.bias", true
	case RoleRootTime2:
		return "m.root.time2", true
	case RoleRootTime2Bias:
		return "m.root.time2.bias", true
	case RoleRootHeading:
		return "m.root.heading", true
	case RoleRootHeadingBias:
		return "m.root.heading.bias", true
	case RoleRootIn:
		return "m.root.in", true
	case RoleRootInBias:
		return "m.root.in.bias", true
	case RoleBodyText:
		return "m.body.text", true
	case RoleBodyTextBias:
		return "m.body.text.bias", true
	case RoleBodyTime1:
		return "m.body.time1", true
	case RoleBodyTime1Bias:
		return "m.body.time1.bias", true
	case RoleBodyTime2:
		return "m.body.time2", true
	case RoleBodyTime2Bias:
		return "m.body.time2.bias", true
	case RoleBodyHeading:
		return "m.body.heading", true
	case RoleBodyHeadingBias:
		return "m.body.heading.bias", true
	case RoleBodyIn:
		return "m.body.in", true
	case RoleBodyInBias:
		return "m.body.in.bias", true
	case RoleBodyOut:
		return "m.body.out", true
	case RoleBodyOutBias:
		return "m.body.out.bias", true
	case RoleFramePos:
		return "m.pos", true
	case RoleNoiseSchedule:
		return "m.schedule", true
	case RoleFrameMean:
		return "m.mean", true
	case RoleFrameStd:
		return "m.std", true
	case RoleBones:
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
	case RoleRootOut, RoleLocalIn,
		RoleRootText, RoleRootTime1, RoleRootTime2, RoleRootHeading, RoleRootIn,
		RoleBodyText, RoleBodyTime1, RoleBodyTime2, RoleBodyHeading, RoleBodyIn, RoleBodyOut:
		return true
	}
	return false
}

// motionExpanded is Role.Expanded for the motion roles: the vectors.
func motionExpanded(r Role) bool {
	return motionRole(r) && !motionMatrix(r) && r != RoleFramePos && r != RoleNoiseSchedule
}
