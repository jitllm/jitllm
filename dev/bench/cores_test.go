package bench

import "testing"

func TestForeignIsOtherProcessesShareOfTheProcesssCores(t *testing.T) {
	// cpu0 and cpu1 are the process's; cpu2's 500 busy ticks are not counted.
	at := func(cpu0User, cpu0Idle, cpu1User, cpu1Wait, cpu2User, utime, stime string) coreTicks {
		c, err := parseCoreTicks("cpu  9 9 9 9 9\n"+
			"cpu0 "+cpu0User+" 0 0 "+cpu0Idle+" 0 0 0 0 0 0\n"+
			"cpu1 "+cpu1User+" 0 0 0 "+cpu1Wait+" 0 0 0 0 0\n"+
			"cpu2 "+cpu2User+" 0 0 0 0 0 0 0 0 0\nintr 1\n",
			"42 (a) b) R 1 1 1 0 -1 0 0 0 0 0 "+utime+" "+stime+" 0 0\n", []int{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	was := at("1000", "1000", "1000", "1000", "0", "300", "100")
	// 200 ticks on cpu0 and cpu1, 100 of them busy, 60 of those the process's.
	now := at("1100", "1000", "1000", "1100", "500", "350", "110")
	if got := now.foreign(was); got != 20 {
		t.Errorf("foreign share %v%%, want 20%%", got)
	}
}
