// Package rules compiles a deliberately small, allocation-free interaction DSL.
// Supported statements: when neighbor_species == N: energy += X
// and when neighbor_alive: energy += X. Rules run only when explicitly enabled.
package rules

import (
	"fmt"
	"strconv"
	"strings"
)

type Op struct {
	Species    int
	CheckAlive bool
	Delta      float32
}
type Program struct {
	Ops     []Op
	Version int
}

func Compile(src string) (Program, error) {
	p := Program{Version: 1}
	for n, line := range strings.Split(src, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.Split(line, ":")
		if len(parts) != 2 {
			return p, fmt.Errorf("line %d: expected condition: energy += value", n+1)
		}
		cond := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(parts[0]), "when "))
		rhs := strings.TrimSpace(parts[1])
		if !strings.HasPrefix(rhs, "energy +=") {
			return p, fmt.Errorf("line %d: only energy += is supported", n+1)
		}
		delta, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimPrefix(rhs, "energy +=")), 32)
		if err != nil || delta < -1 || delta > 1 {
			return p, fmt.Errorf("line %d: energy delta must be between -1 and 1", n+1)
		}
		op := Op{Species: -1, Delta: float32(delta)}
		if cond == "neighbor_alive" {
			op.CheckAlive = true
		} else if strings.HasPrefix(cond, "neighbor_species == ") {
			v, e := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(cond, "neighbor_species == ")))
			if e != nil || v < 0 || v > 7 {
				return p, fmt.Errorf("line %d: species id must be 0..7", n+1)
			}
			op.Species = v
		} else {
			return p, fmt.Errorf("line %d: unsupported condition %q", n+1, cond)
		}
		p.Ops = append(p.Ops, op)
	}
	if len(p.Ops) == 0 {
		return p, fmt.Errorf("rule has no operations")
	}
	return p, nil
}
