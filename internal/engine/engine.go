package engine

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"

	"neural-life/internal/rules"
)

const (
	InputSize   = 29
	HiddenSize  = 64
	OutputSize  = 27
	WeightCount = InputSize*HiddenSize + HiddenSize + HiddenSize*OutputSize + OutputSize
)

var ErrCellOutOfRange = errors.New("cell id out of range")

type Config struct {
	Width             int               `json:"width"`
	Height            int               `json:"height"`
	Workers           int               `json:"workers"`
	InitialDensity    float64           `json:"initialDensity"`
	TargetTPS         float64           `json:"targetTPS"`
	MutationRate      float64           `json:"mutationRate"`
	MutationStrength  float64           `json:"mutationStrength"`
	SurvivalThreshold float64           `json:"survivalThreshold"`
	BirthThreshold    float64           `json:"birthThreshold"`
	EnergyDrain       float64           `json:"energyDrain"`
	EnergyRecovery    float64           `json:"energyRecovery"`
	BackendMode       string            `json:"backendMode"`
	GPUURL            string            `json:"gpuUrl"`
	Seed              int64             `json:"seed"`
	CheckpointDir     string            `json:"checkpointDir"`
	InitialMode       string            `json:"initialMode"`
	Species           []Species         `json:"species,omitempty"`
	TraitDefinitions  []TraitDefinition `json:"traitDefinitions,omitempty"`
	RuleEnabled       bool              `json:"ruleEnabled"`
	ActiveRuleID      *int64            `json:"activeRuleId,omitempty"`
	ActiveRuleCode    string            `json:"activeRuleCode,omitempty"`
	ActiveRuleVersion int               `json:"activeRuleVersion,omitempty"`
}

type TraitDefinition struct {
	Key         string  `json:"key"`
	Name        string  `json:"name"`
	Description string  `json:"description,omitempty"`
	Default     float64 `json:"default"`
	Min         float64 `json:"min"`
	Max         float64 `json:"max"`
}

type Species struct {
	ID                      uint8              `json:"id"`
	Name                    string             `json:"name"`
	Description             string             `json:"description"`
	Color                   string             `json:"color"`
	CanReproduce            bool               `json:"canReproduce"`
	CanConsume              bool               `json:"canConsume"`
	FoodMask                uint8              `json:"foodMask"`
	EnergyGain              float32            `json:"energyGain"`
	InitialPercent          float64            `json:"initialPercent"`
	MaxPopulationPercent    float64            `json:"maxPopulationPercent"`
	MaxEnergy               float32            `json:"maxEnergy"`
	Stamina                 float32            `json:"stamina"`
	StaminaDrain            float32            `json:"staminaDrain"`
	StaminaRecovery         float32            `json:"staminaRecovery"`
	HuntStaminaCost         float32            `json:"huntStaminaCost"`
	ReproductionStaminaCost float32            `json:"reproductionStaminaCost"`
	ReproductionCost        float32            `json:"reproductionCost"`
	MutationRate            float64            `json:"mutationRate"`
	MutationStrength        float64            `json:"mutationStrength"`
	EnergyDrain             float32            `json:"energyDrain"`
	EnergyRecovery          float32            `json:"energyRecovery"`
	HuntGain                float32            `json:"huntGain"`
	HuntDamage              float32            `json:"huntDamage"`
	Protection              float32            `json:"protection"`
	Traits                  map[string]float64 `json:"traits,omitempty"`
}

type SpeciesStats struct {
	ID                uint8   `json:"id"`
	Name              string  `json:"name"`
	Count             int     `json:"count"`
	Births            uint64  `json:"births"`
	Deaths            uint64  `json:"deaths"`
	Eaten             uint64  `json:"eaten"`
	AverageEnergy     float64 `json:"averageEnergy"`
	PopulationPercent float64 `json:"populationPercent"`
}

func DefaultSpecies() []Species {
	return []Species{
		{ID: 0, Name: "Обычные", Description: "Размножающиеся клетки", Color: "#65d6a6", CanReproduce: true, EnergyGain: 0.15, InitialPercent: 80, MaxPopulationPercent: 75, MaxEnergy: 1, Stamina: 1, StaminaDrain: 0.001, StaminaRecovery: 0.01, ReproductionStaminaCost: 0.08, ReproductionCost: 0.08, MutationRate: 0.001, MutationStrength: 0.12, EnergyDrain: 0.0015, EnergyRecovery: 0.00015, HuntGain: 0.2, HuntDamage: 0.2, Protection: 0.05},
		{ID: 1, Name: "Нейтральные", Description: "Не размножаются и не охотятся", Color: "#7aa7ff", CanReproduce: false, InitialPercent: 15, MaxPopulationPercent: 100, MaxEnergy: 1, Stamina: 1, StaminaDrain: 0.0005, StaminaRecovery: 0.015, MutationRate: 0.0005, MutationStrength: 0.05, EnergyDrain: 0.0005, EnergyRecovery: 0.0003, Protection: 0.1},
		{ID: 2, Name: "Хищники", Description: "Поглощают выбранные виды", Color: "#ff657a", CanReproduce: true, CanConsume: true, FoodMask: 7, EnergyGain: 0.35, InitialPercent: 5, MaxPopulationPercent: 25, MaxEnergy: 1, Stamina: 1, StaminaDrain: 0.002, StaminaRecovery: 0.008, HuntStaminaCost: 0.04, ReproductionStaminaCost: 0.12, ReproductionCost: 0.12, MutationRate: 0.0015, MutationStrength: 0.15, EnergyDrain: 0.002, EnergyRecovery: 0.0001, HuntGain: 0.35, HuntDamage: 0.5, Protection: 0.02},
	}
}

type CellState struct {
	Species uint8
	Alive   bool
	Energy  float32
	Stamina float32
	Age     uint32
	Memory  [16]float32
}

type WeightChange struct {
	Index int
	Value float32
}
type CellWeightPatch struct {
	Target  int
	Parent  int
	Changes []WeightChange
}

type Status struct {
	Running           bool    `json:"running"`
	Generation        uint64  `json:"generation"`
	Width             int     `json:"width"`
	Height            int     `json:"height"`
	Cells             int     `json:"cells"`
	Alive             int     `json:"alive"`
	Workers           int     `json:"workers"`
	TargetTPS         float64 `json:"targetTps"`
	LastStepMS        float64 `json:"lastStepMs"`
	ModelBytes        int     `json:"modelBytesPerCell"`
	TotalModelBytes   uint64  `json:"totalModelBytes"`
	MutationRate      float64 `json:"mutationRate"`
	MutationStrength  float64 `json:"mutationStrength"`
	SurvivalThreshold float64 `json:"survivalThreshold"`
	BirthThreshold    float64 `json:"birthThreshold"`
	EnergyDrain       float64 `json:"energyDrain"`
	EnergyRecovery    float64 `json:"energyRecovery"`
	Backend           string  `json:"backend"`
	GPUDevice         string  `json:"gpuDevice,omitempty"`
	GPUPrecision      string  `json:"gpuPrecision,omitempty"`
	GPUReason         string  `json:"gpuReason,omitempty"`
	GPUVRAMTotalBytes uint64  `json:"gpuVramTotalBytes,omitempty"`
	GPUVRAMFreeBytes  uint64  `json:"gpuVramFreeBytes,omitempty"`
	ActualTPS         float64 `json:"actualTps"`
}

type CellInfo struct {
	ID                     int       `json:"id"`
	Species                uint8     `json:"species"`
	SpeciesName            string    `json:"speciesName"`
	X                      int       `json:"x"`
	Y                      int       `json:"y"`
	Alive                  bool      `json:"alive"`
	Energy                 float32   `json:"energy"`
	Stamina                float32   `json:"stamina"`
	Age                    uint32    `json:"age"`
	Memory                 []float32 `json:"memory"`
	WeightCount            int       `json:"weightCount"`
	MeanAbsWeight          float64   `json:"meanAbsWeight"`
	MinWeight              float32   `json:"minWeight"`
	MaxWeight              float32   `json:"maxWeight"`
	FirstWeights           []float32 `json:"firstWeights"`
	WeightLogicalBytes     int       `json:"weightLogicalBytes"`
	MemoryLogicalBytes     int       `json:"memoryLogicalBytes"`
	StateLogicalBytes      int       `json:"stateLogicalBytes"`
	WeightLen              int       `json:"weightLen"`
	WeightCap              int       `json:"weightCap"`
	MemoryLen              int       `json:"memoryLen"`
	MemoryCap              int       `json:"memoryCap"`
	StateArrayLen          int       `json:"stateArrayLen"`
	StateArrayCap          int       `json:"stateArrayCap"`
	CPUArrayShareBytes     int       `json:"cpuArrayShareBytes"`
	GPUCopyBytes           int       `json:"gpuCopyBytes"`
	CellStructBytes        int       `json:"cellStructBytes"`
	CPUBackingArrayBytes   uint64    `json:"cpuBackingArrayBytes"`
	StateBackingArrayBytes uint64    `json:"stateBackingArrayBytes"`
}

type Engine struct {
	mu                sync.RWMutex
	checkpointMu      sync.Mutex
	cfg               Config
	maxCells          int
	states            []CellState
	nextStates        []CellState
	weights           []float32
	birthScore        []float32
	birthDir          []uint8
	generation        uint64
	alive             int
	predatorAlive     int
	speciesCounts     [8]int
	speciesTable      [8]Species
	births            [8]uint64
	deaths            [8]uint64
	eaten             [8]uint64
	running           bool
	lastStep          time.Duration
	lastGenerationAt  time.Time
	actualTPS         float64
	gpu               *GPUClient
	gpuReady          bool
	gpuDevice         string
	gpuPrecision      string
	gpuReason         string
	gpuRetryAt        time.Time
	gpuVRAMTotalBytes uint64
	gpuVRAMFreeBytes  uint64
	ruleProgram       rules.Program
	closed            chan struct{}
	wake              chan struct{}
}

func WeightCountPerCell() int { return WeightCount }
func CellModelBytes() int     { return WeightCount*4 + 1 + 1 + 4 + 4 + 4 + 16*4 }

func New(cfg Config, maxCells int) (*Engine, error) {
	if maxCells <= 0 {
		maxCells = 1_000_000
	}
	cfg = normalizeConfig(cfg)
	if err := validateConfig(cfg, maxCells); err != nil {
		return nil, err
	}
	e := &Engine{cfg: cfg, maxCells: maxCells, closed: make(chan struct{}), wake: make(chan struct{}, 1)}
	if cfg.GPUURL != "" {
		e.gpu = NewGPUClient(cfg.GPUURL)
	}
	if err := e.allocateAndSeed(cfg); err != nil {
		return nil, err
	}
	if e.gpu != nil && cfg.BackendMode != "cpu" {
		if err := e.initializeGPU(); err != nil {
			e.gpuReason = err.Error()
			e.gpuRetryAt = time.Now().Add(10 * time.Second)
			if cfg.BackendMode == "gpu" {
				return nil, err
			}
		}
	} else if cfg.BackendMode == "gpu" {
		return nil, errors.New("GPU mode requested but LIFE_GPU_URL is empty")
	}
	go e.runLoop()
	return e, nil
}

func normalizeConfig(c Config) Config {
	if c.Workers <= 0 {
		c.Workers = runtime.NumCPU()
	}
	if c.TargetTPS <= 0 {
		c.TargetTPS = 5
	}
	if c.InitialMode == "" {
		// New fields should show the configured species mix by default.
		// "uniform" remains available for legacy single-species experiments.
		c.InitialMode = "random"
	}
	if len(c.Species) == 0 {
		c.Species = DefaultSpecies()
	}
	if c.CheckpointDir == "" {
		c.CheckpointDir = "./checkpoints"
	}
	if c.BackendMode == "" {
		c.BackendMode = "auto"
	}
	return c
}

func validateConfig(c Config, maxCells int) error {
	if c.Width < 4 || c.Height < 4 {
		return fmt.Errorf("width and height must be >= 4")
	}
	if c.Width > 8192 || c.Height > 8192 {
		return fmt.Errorf("width and height must be <= 8192")
	}
	if c.Width > maxCells/c.Height {
		return fmt.Errorf("grid has more than LIFE_MAX_CELLS=%d cells", maxCells)
	}
	if c.Workers < 1 || c.Workers > 512 {
		return fmt.Errorf("workers must be between 1 and 512")
	}
	if math.IsNaN(c.InitialDensity) || math.IsInf(c.InitialDensity, 0) || c.InitialDensity < 0 || c.InitialDensity > 1 {
		return fmt.Errorf("initialDensity must be between 0 and 1")
	}
	if math.IsNaN(c.TargetTPS) || math.IsInf(c.TargetTPS, 0) || c.TargetTPS < 0.1 || c.TargetTPS > 1000 {
		return fmt.Errorf("targetTPS must be between 0.1 and 1000")
	}
	if math.IsNaN(c.MutationRate) || math.IsInf(c.MutationRate, 0) || c.MutationRate < 0 || c.MutationRate > 0.1 {
		return fmt.Errorf("mutationRate must be between 0 and 0.1")
	}
	if math.IsNaN(c.MutationStrength) || c.MutationStrength < 0 || c.MutationStrength > 2 {
		return fmt.Errorf("mutationStrength must be between 0 and 2")
	}
	if math.IsNaN(c.SurvivalThreshold) || c.SurvivalThreshold < -1 || c.SurvivalThreshold > 1 {
		return fmt.Errorf("survivalThreshold must be between -1 and 1")
	}
	if math.IsNaN(c.BirthThreshold) || c.BirthThreshold < 0 || c.BirthThreshold > 1 {
		return fmt.Errorf("birthThreshold must be between 0 and 1")
	}
	if math.IsNaN(c.EnergyDrain) || c.EnergyDrain < 0 || c.EnergyDrain > 0.1 {
		return fmt.Errorf("energyDrain must be between 0 and 0.1")
	}
	if math.IsNaN(c.EnergyRecovery) || c.EnergyRecovery < 0 || c.EnergyRecovery > 0.1 {
		return fmt.Errorf("energyRecovery must be between 0 and 0.1")
	}
	if c.InitialMode != "uniform" && c.InitialMode != "random" {
		return fmt.Errorf("initialMode must be uniform or random")
	}
	seenSpecies := map[uint8]bool{}
	totalPct := 0.0
	traitKeys := map[string]bool{}
	for _, td := range c.TraitDefinitions {
		if strings.TrimSpace(td.Key) == "" || strings.TrimSpace(td.Name) == "" || td.Min > td.Max || td.Default < td.Min || td.Default > td.Max || traitKeys[td.Key] {
			return fmt.Errorf("invalid or duplicate trait definition %q", td.Key)
		}
		traitKeys[td.Key] = true
	}
	traitByKey := map[string]TraitDefinition{}
	for _, td := range c.TraitDefinitions {
		traitByKey[td.Key] = td
	}
	for _, sp := range c.Species {
		if strings.TrimSpace(sp.Name) == "" {
			return fmt.Errorf("species name is required")
		}
		if len(sp.Color) != 7 || sp.Color[0] != '#' {
			return fmt.Errorf("species color must be #RRGGBB")
		}
		if _, err := strconv.ParseUint(sp.Color[1:], 16, 32); err != nil {
			return fmt.Errorf("species color must be #RRGGBB")
		}
		if sp.ID > 7 || seenSpecies[sp.ID] {
			return fmt.Errorf("species IDs must be unique and in range 0..7")
		}
		seenSpecies[sp.ID] = true
		if sp.InitialPercent < 0 || sp.InitialPercent > 100 {
			return fmt.Errorf("species initialPercent must be 0..100")
		}
		totalPct += sp.InitialPercent
		if sp.EnergyGain < 0 || sp.EnergyGain > 1 {
			return fmt.Errorf("species energyGain must be 0..1")
		}
		if sp.MaxPopulationPercent < 0 || sp.MaxPopulationPercent > 100 {
			return fmt.Errorf("species maxPopulationPercent must be 0..100")
		}
		for name, value := range map[string]float64{"maxEnergy": float64(sp.MaxEnergy), "stamina": float64(sp.Stamina), "staminaDrain": float64(sp.StaminaDrain), "staminaRecovery": float64(sp.StaminaRecovery), "huntStaminaCost": float64(sp.HuntStaminaCost), "reproductionStaminaCost": float64(sp.ReproductionStaminaCost), "reproductionCost": float64(sp.ReproductionCost), "mutationRate": sp.MutationRate, "mutationStrength": sp.MutationStrength, "energyDrain": float64(sp.EnergyDrain), "energyRecovery": float64(sp.EnergyRecovery), "huntGain": float64(sp.HuntGain), "huntDamage": float64(sp.HuntDamage), "protection": float64(sp.Protection)} {
			if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 || value > 2 {
				return fmt.Errorf("species %s must be between 0 and 2", name)
			}
		}
		for key, value := range sp.Traits {
			if strings.TrimSpace(key) == "" || len(key) > 48 || math.IsNaN(value) || math.IsInf(value, 0) {
				return fmt.Errorf("invalid custom trait %q", key)
			}
			if td, ok := traitByKey[key]; ok && (value < td.Min || value > td.Max) {
				return fmt.Errorf("trait %s for species %s must be between %v and %v", key, sp.Name, td.Min, td.Max)
			}
		}
	}
	if len(c.Species) == 0 || totalPct > 100.0001 {
		return fmt.Errorf("species distribution must be non-empty and total <= 100%%")
	}
	if c.BackendMode != "auto" && c.BackendMode != "cpu" && c.BackendMode != "gpu" {
		return fmt.Errorf("backendMode must be auto, cpu, or gpu")
	}
	return nil
}

func (e *Engine) allocateAndSeed(cfg Config) error {
	e.speciesTable = makeSpeciesTable(cfg)
	n := cfg.Width * cfg.Height
	if n > e.maxCells {
		return fmt.Errorf("grid has %d cells; maximum is %d", n, e.maxCells)
	}
	states := make([]CellState, n)
	weights := make([]float32, n*WeightCount)
	var alive int
	e.predatorAlive = 0
	e.speciesCounts = [8]int{}
	e.births, e.deaths, e.eaten = [8]uint64{}, [8]uint64{}, [8]uint64{}
	for i := 0; i < n; i++ {
		r := newRNG(uint64(cfg.Seed) ^ (uint64(i+1) * 0x9e3779b97f4a7c15))
		base := i * WeightCount
		initNetwork(weights[base:base+WeightCount], &r)
		if cfg.InitialMode == "random" {
			for k := 0; k < WeightCount; k++ {
				v := weights[base+k]*(0.7+r.float32()*0.6) + (r.float32()*2-1)*0.025
				weights[base+k] = float32(math.Max(-2, math.Min(2, float64(v))))
			}
		}
		states[i].Energy = 0.08 + r.float32()*0.12
		if cfg.InitialMode == "random" {
			for j := 0; j < 16; j++ {
				states[i].Memory[j] = (r.float32()*2 - 1) * 0.25
			}
		}
		if r.float32() < float32(cfg.InitialDensity) {
			states[i].Species = 0
			if cfg.InitialMode == "random" {
				states[i].Species = chooseSpecies(cfg.Species, &r)
			}
			states[i].Alive = true
			states[i].Energy = 0.55 + r.float32()*0.45
			if cfg.InitialMode == "random" {
				states[i].Energy = 0.2 + r.float32()*0.8
			}
			states[i].Energy = min32(e.species(states[i].Species).MaxEnergy, states[i].Energy)
			states[i].Stamina = e.species(states[i].Species).Stamina
			alive++
			if int(states[i].Species) < len(e.speciesCounts) {
				e.speciesCounts[states[i].Species]++
			}
			if e.species(states[i].Species).CanConsume {
				e.predatorAlive++
			}
		}
	}
	e.cfg = cfg
	e.states = states
	e.nextStates = make([]CellState, n)
	e.weights = weights
	e.birthScore = make([]float32, n)
	e.birthDir = make([]uint8, n)
	e.generation = 0
	e.alive = alive
	// predatorAlive was counted while seeding the initial state.
	e.lastStep = 0
	e.lastGenerationAt = time.Time{}
	e.actualTPS = 0
	return nil
}

func chooseSpecies(species []Species, r *rng) uint8 {
	total := 0.0
	for _, sp := range species {
		total += sp.InitialPercent
	}
	if total <= 0 {
		if len(species) > 0 {
			return species[0].ID
		}
		return 0
	}
	v := float64(r.float32()) * total
	acc := 0.0
	for _, sp := range species {
		acc += sp.InitialPercent
		if v < acc {
			return sp.ID
		}
	}
	return species[len(species)-1].ID
}

var fallbackSpecies = Species{ID: 0, Name: "Обычные", Description: "Размножающиеся клетки", Color: "#65d6a6", CanReproduce: true, InitialPercent: 100}
var cardinalDirs = [4]int{1, 3, 5, 7}

func speciesByID(c Config, id uint8) Species {
	for _, s := range c.Species {
		if s.ID == id {
			return s
		}
	}
	return fallbackSpecies
}
func makeSpeciesTable(c Config) [8]Species {
	var table [8]Species
	for _, sp := range c.Species {
		if sp.ID < 8 {
			table[sp.ID] = sp
		}
	}
	return table
}
func (e *Engine) species(id uint8) Species {
	if id < 8 && e.speciesTable[id].Name != "" {
		return e.speciesTable[id]
	}
	return fallbackSpecies
}

func (e *Engine) runLoop() {
	for {
		select {
		case <-e.closed:
			return
		default:
		}
		// Consume stale notifications before inspecting the current state. A pause
		// or configuration change is represented by the protected fields below.
		select {
		case <-e.wake:
		default:
		}
		e.tryReconnectGPU()
		executed, err := e.runStep()
		if !executed {
			select {
			case <-e.closed:
				return
			case <-e.wake:
				continue
			}
		}
		if err != nil {
			if !e.waitOrWake(100 * time.Millisecond) {
				return
			}
			continue
		}
		e.mu.RLock()
		tps, lastStep := e.cfg.TargetTPS, e.lastStep
		e.mu.RUnlock()
		period := time.Duration(float64(time.Second) / tps)
		if wait := period - lastStep; wait > 0 {
			if !e.waitOrWake(wait) {
				return
			}
		}
	}
}

func (e *Engine) waitOrWake(d time.Duration) bool {
	if d <= 0 {
		return true
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-e.closed:
		return false
	case <-e.wake:
		return true
	case <-timer.C:
		return true
	}
}

func (e *Engine) signalWake() {
	select {
	case e.wake <- struct{}{}:
	default:
	}
}

func (e *Engine) Close() {
	select {
	case <-e.closed:
	default:
		close(e.closed)
	}
}

func (e *Engine) Start() {
	e.mu.Lock()
	e.running = true
	e.mu.Unlock()
	e.signalWake()
}

// Pause waits for the current generation to finish, so checkpointing never sees a half-written generation.
func (e *Engine) Pause() {
	e.mu.Lock()
	e.running = false
	e.mu.Unlock()
	e.signalWake()
}

func (e *Engine) Step() error {
	_, err := e.executeStep(false)
	return err
}

func (e *Engine) runStep() (bool, error) {
	return e.executeStep(true)
}

func (e *Engine) executeStep(requireRunning bool) (bool, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if requireRunning && !e.running {
		return false, nil
	}
	started := time.Now()
	if err := e.stepLocked(); err != nil {
		return true, err
	}
	e.lastStep = time.Since(started)
	now := time.Now()
	if !e.lastGenerationAt.IsZero() {
		elapsed := now.Sub(e.lastGenerationAt).Seconds()
		if elapsed > 0 {
			e.actualTPS = 1 / elapsed
		}
	}
	e.lastGenerationAt = now
	return true, nil
}

func (e *Engine) stepLocked() error {
	if len(e.states) == 0 {
		return errors.New("engine has no cells")
	}
	if e.cfg.BackendMode == "gpu" && !e.gpuReady {
		if e.gpuReason != "" {
			return fmt.Errorf("strict GPU backend unavailable: %s", e.gpuReason)
		}
		return errors.New("strict GPU backend unavailable; CPU fallback is disabled")
	}
	if e.gpuReady {
		if err := e.stepGPU(); err == nil {
			return nil
		} else {
			e.gpuReady = false
			e.gpuReason = err.Error()
			e.gpuRetryAt = time.Now().Add(10 * time.Second)
			if e.cfg.BackendMode == "gpu" {
				return err
			}
		}
	}
	return e.stepCPU()
}

func (e *Engine) stepCPU() error {
	n := len(e.states)
	workers := e.cfg.Workers
	if workers > n {
		workers = n
	}
	chunk := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start, end := w*chunk, (w+1)*chunk
		if end > n {
			end = n
		}
		if start >= end {
			continue
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			var input [InputSize]float32
			var hidden [HiddenSize]float32
			var output [OutputSize]float32
			for id := start; id < end; id++ {
				e.computeCell(id, &input, &hidden, &output)
			}
		}(start, end)
	}
	wg.Wait()
	e.resolveBirths(false)
	e.finishGeneration()
	return nil
}

func (e *Engine) stepGPU() error {
	n := len(e.states)
	inputs := make([]float32, n*InputSize)
	workers := e.cfg.Workers
	if workers > n {
		workers = n
	}
	chunk := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start, end := w*chunk, (w+1)*chunk
		if end > n {
			end = n
		}
		if start >= end {
			continue
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for id := start; id < end; id++ {
				e.buildInput(id, inputs[id*InputSize:(id+1)*InputSize])
			}
		}(start, end)
	}
	wg.Wait()
	outputs, err := e.gpu.Infer(inputs, n)
	if err != nil {
		return err
	}
	for id := 0; id < n; id++ {
		e.applyOutput(id, outputs[id*OutputSize:(id+1)*OutputSize])
	}
	patches := e.resolveBirths(true)
	if len(patches) > 0 {
		if err := e.gpu.PatchChildren(patches); err != nil {
			// Reinitialize from the authoritative host copy. If this fails, this
			// generation is still valid and auto mode continues on CPU next step.
			if initErr := e.gpu.Initialize(e.weights); initErr != nil {
				e.gpuReady = false
				e.gpuReason = fmt.Sprintf("patch failed: %v; reinitialize failed: %v", err, initErr)
				e.gpuRetryAt = time.Now().Add(10 * time.Second)
			}
		}
	}
	e.finishGeneration()
	return nil
}

func (e *Engine) resolveBirths(syncGPU bool) []CellWeightPatch {
	// Deterministic arbitration: lowest parent ID wins a contested empty cell.
	patches := make([]CellWeightPatch, 0, 128)
	projected := [8]int{}
	for _, cell := range e.nextStates {
		if cell.Alive {
			projected[cell.Species]++
		}
	}
	for id := 0; id < len(e.states); id++ {
		if !e.states[id].Alive || !e.nextStates[id].Alive || !e.species(e.states[id].Species).CanReproduce || e.birthScore[id] < float32(e.cfg.BirthThreshold) {
			continue
		}
		sp := e.species(e.states[id].Species)
		if e.nextStates[id].Energy < sp.ReproductionCost || e.nextStates[id].Stamina < sp.ReproductionStaminaCost {
			continue
		}
		if sp.MaxPopulationPercent > 0 && float64(projected[sp.ID]+1)/float64(len(e.states))*100 > sp.MaxPopulationPercent {
			continue
		}
		for k := 0; k < 8; k++ {
			d := (int(e.birthDir[id]) + k) % 8
			target, ok := e.neighborID(id, d)
			if !ok || e.nextStates[target].Alive {
				continue
			}
			copy(e.weights[target*WeightCount:(target+1)*WeightCount], e.weights[id*WeightCount:(id+1)*WeightCount])
			var changes []WeightChange
			changes = e.mutateChild(target, id, syncGPU)
			parent := e.nextStates[id]
			e.nextStates[target] = CellState{Alive: true, Species: e.states[id].Species, Energy: min32(sp.MaxEnergy, 0.42), Stamina: sp.Stamina * 0.7, Age: 0, Memory: parent.Memory}
			e.nextStates[id].Energy = clamp01(parent.Energy - sp.ReproductionCost)
			e.nextStates[id].Stamina = max32(0, e.nextStates[id].Stamina-sp.ReproductionStaminaCost)
			projected[sp.ID]++
			if syncGPU {
				patches = append(patches, CellWeightPatch{Target: target, Parent: id, Changes: changes})
			}
			break
		}
	}
	return patches
}

func (e *Engine) finishGeneration() {
	e.applySpeciesInteractions()
	if e.cfg.RuleEnabled {
		e.applyUserRule()
	}
	for i := range e.states {
		old, next := e.states[i], e.nextStates[i]
		if old.Alive && !next.Alive {
			e.deaths[old.Species]++
		}
		if !old.Alive && next.Alive {
			e.births[next.Species]++
		}
	}
	e.states, e.nextStates = e.nextStates, e.states
	e.generation++
	e.alive = 0
	e.predatorAlive = 0
	e.speciesCounts = [8]int{}
	for i := range e.states {
		if e.states[i].Alive {
			e.alive++
			if int(e.states[i].Species) < len(e.speciesCounts) {
				e.speciesCounts[e.states[i].Species]++
			}
			if e.species(e.states[i].Species).CanConsume {
				e.predatorAlive++
			}
		}
	}
}

func (e *Engine) applySpeciesInteractions() {
	// Zero predators means this optional stage has no work to do.
	if len(e.cfg.Species) <= 1 || e.predatorAlive == 0 {
		return
	}
	for id := range e.states {
		predator := e.states[id]
		if !predator.Alive || !e.nextStates[id].Alive {
			continue
		}
		sp := e.species(predator.Species)
		if !sp.CanConsume {
			continue
		}
		for d := 0; d < 8; d++ {
			j, ok := e.neighborID(id, d)
			if !ok || !e.nextStates[j].Alive {
				continue
			}
			victim := e.species(e.nextStates[j].Species)
			bit := uint8(1) << victim.ID
			if sp.FoodMask&bit == 0 {
				continue
			}
			if sp.HuntDamage < victim.Protection || e.nextStates[id].Stamina < sp.HuntStaminaCost {
				continue
			}
			e.nextStates[id].Stamina = max32(0, e.nextStates[id].Stamina-sp.HuntStaminaCost)
			e.nextStates[j].Alive = false
			e.nextStates[j].Energy = 0.03
			e.nextStates[id].Energy = clamp01(e.nextStates[id].Energy + sp.HuntGain)
			e.eaten[sp.ID]++
			break
		}
	}
}
func selfSpecies(id int, states []CellState) uint8 { return states[id].Species }

func (e *Engine) SetInteractionRule(code string, enabled bool) error {
	var program rules.Program
	var err error
	if enabled {
		program, err = rules.Compile(code)
		if err != nil {
			return err
		}
	}
	e.mu.Lock()
	e.ruleProgram = program
	e.cfg.RuleEnabled = enabled
	if enabled {
		e.cfg.ActiveRuleCode = code
	} else {
		e.cfg.ActiveRuleCode = ""
		e.cfg.ActiveRuleID = nil
		e.cfg.ActiveRuleVersion = 0
	}
	e.mu.Unlock()
	e.signalWake()
	return nil
}
func (e *Engine) applyUserRule() {
	if len(e.ruleProgram.Ops) == 0 {
		return
	}
	for id := range e.nextStates {
		if !e.nextStates[id].Alive {
			continue
		}
		delta := float32(0)
		for _, dir := range cardinalDirs {
			j, ok := e.neighborID(id, dir)
			if !ok {
				continue
			}
			n := e.nextStates[j]
			for _, op := range e.ruleProgram.Ops {
				if op.CheckAlive && n.Alive {
					delta += op.Delta
				} else if op.Species >= 0 && n.Alive && int(n.Species) == op.Species {
					delta += op.Delta
				}
			}
		}
		e.nextStates[id].Energy = clamp01(e.nextStates[id].Energy + delta)
	}
}

func (e *Engine) computeCell(id int, input *[InputSize]float32, hidden *[HiddenSize]float32, output *[OutputSize]float32) {
	e.buildInput(id, input[:])
	base := id * WeightCount
	forward(e.weights[base:base+WeightCount], input, hidden, output)
	e.applyOutput(id, output[:])
}

func (e *Engine) buildInput(id int, input []float32) {
	state := e.states[id]
	neighborCount := 0
	energySum := float32(0)
	for d := 0; d < 8; d++ {
		input[3+d] = 0
	}
	for d := 0; d < 8; d++ {
		j, ok := e.neighborID(id, d)
		if !ok {
			continue
		}
		if e.states[j].Alive {
			neighborCount++
			energySum += e.states[j].Energy
			input[3+d] = 1
		}
	}
	meanEnergy := float32(0)
	if neighborCount > 0 {
		meanEnergy = energySum / float32(neighborCount)
	}
	input[0] = 0
	if state.Alive {
		input[0] = 1
	}
	input[1] = state.Energy
	input[2] = float32(state.Age) / (float32(state.Age) + 1000)
	input[11] = meanEnergy
	input[12] = float32(neighborCount) / 8
	for i := 0; i < 16; i++ {
		input[13+i] = state.Memory[i]
	}
}

func (e *Engine) applyOutput(id int, output []float32) {
	state := e.states[id]
	next := state
	for i := 0; i < 16; i++ {
		next.Memory[i] = output[2+i]
	}
	if state.Alive {
		sp := e.species(state.Species)
		next.Stamina = min32(sp.Stamina, clamp01(state.Stamina-sp.StaminaDrain+sp.StaminaRecovery))
		drain := float32(e.cfg.EnergyDrain) + sp.EnergyDrain
		next.Energy = min32(sp.MaxEnergy, clamp01(state.Energy+output[1]*0.018-drain))
		next.Age = state.Age + 1
		next.Alive = output[0] > float32(e.cfg.SurvivalThreshold) && next.Energy > 0.015
	} else {
		next.Alive = false
		sp := e.species(state.Species)
		next.Energy = min32(sp.MaxEnergy, state.Energy+float32(e.cfg.EnergyRecovery)+sp.EnergyRecovery)
		next.Stamina = min32(sp.Stamina, state.Stamina+sp.StaminaRecovery)
	}
	e.nextStates[id] = next
	e.birthScore[id] = 0
	e.birthDir[id] = 0
	if state.Alive && next.Alive {
		e.birthScore[id] = (output[18] + 1) * 0.5
		best := 0
		for k := 1; k < 8; k++ {
			if output[19+k] > output[19+best] {
				best = k
			}
		}
		e.birthDir[id] = uint8(best)
	}
}

func forward(w []float32, input *[InputSize]float32, hidden *[HiddenSize]float32, output *[OutputSize]float32) {
	w1 := w[:HiddenSize*InputSize]
	b1 := w[HiddenSize*InputSize : HiddenSize*InputSize+HiddenSize]
	w2Start := HiddenSize*InputSize + HiddenSize
	w2 := w[w2Start : w2Start+OutputSize*HiddenSize]
	b2 := w[w2Start+OutputSize*HiddenSize:]
	for h := 0; h < HiddenSize; h++ {
		sum := b1[h]
		row := w1[h*InputSize : (h+1)*InputSize]
		for j := 0; j < InputSize; j++ {
			sum += row[j] * input[j]
		}
		hidden[h] = float32(math.Tanh(float64(sum)))
	}
	for o := 0; o < OutputSize; o++ {
		sum := b2[o]
		row := w2[o*HiddenSize : (o+1)*HiddenSize]
		for h := 0; h < HiddenSize; h++ {
			sum += row[h] * hidden[h]
		}
		output[o] = float32(math.Tanh(float64(sum)))
	}
}

func (e *Engine) mutateChild(target, parent int, collect bool) []WeightChange {
	sp := e.species(e.states[parent].Species)
	rate := sp.MutationRate
	if rate <= 0 {
		return nil
	}
	count := int(float64(WeightCount) * rate)
	if count < 1 {
		count = 1
	}
	if count > 32 {
		count = 32
	}
	r := newRNG(uint64(e.generation+1)*0x9e3779b97f4a7c15 ^ uint64(target+1)*0xbf58476d1ce4e5b9 ^ uint64(parent+1))
	base := target * WeightCount
	var changed map[int]float32
	if collect {
		changed = make(map[int]float32, count)
	}
	for i := 0; i < count; i++ {
		idx := int(r.next() % WeightCount)
		delta := (r.float32()*2 - 1) * float32(sp.MutationStrength)
		e.weights[base+idx] = float32(math.Max(-2, math.Min(2, float64(e.weights[base+idx]+delta))))
		if collect {
			changed[idx] = e.weights[base+idx]
		}
	}
	if !collect {
		return nil
	}
	indexes := make([]int, 0, len(changed))
	for idx := range changed {
		indexes = append(indexes, idx)
	}
	sort.Ints(indexes)
	changes := make([]WeightChange, 0, len(indexes))
	for _, idx := range indexes {
		changes = append(changes, WeightChange{Index: idx, Value: changed[idx]})
	}
	return changes
}

func (e *Engine) neighborID(id, dir int) (int, bool) {
	x, y := id%e.cfg.Width, id/e.cfg.Width
	// Clockwise from north-west.
	var dxs = [8]int{-1, 0, 1, 1, 1, 0, -1, -1}
	var dys = [8]int{-1, -1, -1, 0, 1, 1, 1, 0}
	nx, ny := x+dxs[dir], y+dys[dir]
	if nx < 0 || ny < 0 || nx >= e.cfg.Width || ny >= e.cfg.Height {
		return 0, false
	}
	return ny*e.cfg.Width + nx, true
}

func (e *Engine) SpeciesStatistics() []SpeciesStats {
	e.mu.RLock()
	defer e.mu.RUnlock()
	var energy [8]float64
	for _, cell := range e.states {
		if cell.Alive && cell.Species < 8 {
			energy[cell.Species] += float64(cell.Energy)
		}
	}
	out := make([]SpeciesStats, 0, len(e.cfg.Species))
	for _, sp := range e.cfg.Species {
		count := e.speciesCounts[sp.ID]
		avg := 0.0
		if count > 0 {
			avg = energy[sp.ID] / float64(count)
		}
		pct := 0.0
		if len(e.states) > 0 {
			pct = float64(count) / float64(len(e.states)) * 100
		}
		out = append(out, SpeciesStats{ID: sp.ID, Name: sp.Name, Count: count, Births: e.births[sp.ID], Deaths: e.deaths[sp.ID], Eaten: e.eaten[sp.ID], AverageEnergy: avg, PopulationPercent: pct})
	}
	return out
}

func (e *Engine) SpeciesCounts() map[uint8]int {
	e.mu.RLock()
	defer e.mu.RUnlock()
	counts := make(map[uint8]int, len(e.cfg.Species))
	for _, sp := range e.cfg.Species {
		counts[sp.ID] = e.speciesCounts[sp.ID]
	}
	return counts
}

func (e *Engine) Status() Status {
	e.mu.RLock()
	defer e.mu.RUnlock()
	backend := "CPU"
	if e.gpuReady {
		backend = "CUDA"
	} else if e.cfg.BackendMode == "gpu" {
		backend = "GPU-ERROR"
	}
	lastMS := float64(e.lastStep.Microseconds()) / 1000
	actual := e.actualTPS
	return Status{Running: e.running, Generation: e.generation, Width: e.cfg.Width, Height: e.cfg.Height,
		Cells: len(e.states), Alive: e.alive, Workers: e.cfg.Workers, TargetTPS: e.cfg.TargetTPS,
		LastStepMS: lastMS, ActualTPS: actual, ModelBytes: CellModelBytes(),
		TotalModelBytes: uint64(len(e.weights)) * 4, MutationRate: e.cfg.MutationRate,
		MutationStrength: e.cfg.MutationStrength, SurvivalThreshold: e.cfg.SurvivalThreshold,
		BirthThreshold: e.cfg.BirthThreshold, EnergyDrain: e.cfg.EnergyDrain, EnergyRecovery: e.cfg.EnergyRecovery,
		Backend: backend, GPUDevice: e.gpuDevice, GPUPrecision: e.gpuPrecision, GPUReason: e.gpuReason, GPUVRAMTotalBytes: e.gpuVRAMTotalBytes, GPUVRAMFreeBytes: e.gpuVRAMFreeBytes}
}

func (e *Engine) Config() Config { e.mu.RLock(); defer e.mu.RUnlock(); return e.cfg }

func (e *Engine) initializeGPU() error {
	if e.gpu == nil {
		return errors.New("GPU worker is not configured")
	}
	if err := e.gpu.Initialize(e.weights); err != nil {
		return err
	}
	health, err := e.gpu.Health()
	if err != nil {
		return err
	}
	e.gpuReady = true
	e.gpuReason = ""
	if v, ok := health["device"].(string); ok {
		e.gpuDevice = v
	}
	if v, ok := health["precision"].(string); ok {
		e.gpuPrecision = v
	}
	if v, ok := health["vramTotalBytes"].(float64); ok {
		e.gpuVRAMTotalBytes = uint64(v)
	}
	if v, ok := health["vramFreeBytes"].(float64); ok {
		e.gpuVRAMFreeBytes = uint64(v)
	}
	return nil
}

func (e *Engine) tryReconnectGPU() {
	e.mu.RLock()
	shouldTry := e.gpu != nil && !e.gpuReady && e.cfg.BackendMode != "cpu" && !time.Now().Before(e.gpuRetryAt)
	e.mu.RUnlock()
	if !shouldTry {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.gpu == nil || e.gpuReady || e.cfg.BackendMode == "cpu" || time.Now().Before(e.gpuRetryAt) {
		return
	}
	if err := e.initializeGPU(); err != nil {
		e.gpuReason = err.Error()
		e.gpuRetryAt = time.Now().Add(10 * time.Second)
	}
}

func (e *Engine) UpdateLiveConfig(c Config) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	next := e.cfg
	next.TargetTPS = c.TargetTPS
	next.Workers = c.Workers
	next.MutationRate = c.MutationRate
	next.MutationStrength = c.MutationStrength
	next.SurvivalThreshold = c.SurvivalThreshold
	next.BirthThreshold = c.BirthThreshold
	next.EnergyDrain = c.EnergyDrain
	next.EnergyRecovery = c.EnergyRecovery
	next.RuleEnabled = c.RuleEnabled
	next.ActiveRuleID = c.ActiveRuleID
	next.ActiveRuleCode = c.ActiveRuleCode
	next.ActiveRuleVersion = c.ActiveRuleVersion
	next.InitialMode = c.InitialMode
	speciesChanged := len(c.Species) > 0
	if speciesChanged {
		next.Species = append([]Species(nil), c.Species...)
	}
	if c.TraitDefinitions != nil {
		next.TraitDefinitions = append([]TraitDefinition(nil), c.TraitDefinitions...)
	}
	if c.BackendMode != "" {
		next.BackendMode = c.BackendMode
	}
	if c.TraitDefinitions != nil || speciesChanged {
		allowed := make(map[string]TraitDefinition, len(next.TraitDefinitions))
		for _, td := range next.TraitDefinitions {
			allowed[td.Key] = td
		}
		for i := range next.Species {
			if next.Species[i].Traits == nil {
				next.Species[i].Traits = make(map[string]float64)
			}
			for key, td := range allowed {
				if _, ok := next.Species[i].Traits[key]; !ok {
					next.Species[i].Traits[key] = td.Default
				}
			}
			for key := range next.Species[i].Traits {
				if _, ok := allowed[key]; !ok {
					delete(next.Species[i].Traits, key)
				}
			}
		}
	}
	if err := validateConfig(next, e.maxCells); err != nil {
		return err
	}
	if speciesChanged {
		present := map[uint8]bool{}
		for _, sp := range next.Species {
			present[sp.ID] = true
		}
		for _, cell := range e.states {
			if cell.Alive && !present[cell.Species] {
				return fmt.Errorf("cannot remove species ID %d while living cells of this species exist; remap or clear the population first", cell.Species)
			}
		}
	}
	if speciesChanged {
		e.predatorAlive = 0
		for _, st := range e.states {
			if st.Alive && speciesByID(next, st.Species).CanConsume {
				e.predatorAlive++
			}
		}
	}
	oldBackend := e.cfg.BackendMode
	if next.BackendMode != oldBackend {
		if next.BackendMode == "cpu" {
			e.gpuReady = false
			e.gpuReason = ""
		} else if !e.gpuReady {
			if e.gpu == nil && next.GPUURL != "" {
				e.gpu = NewGPUClient(next.GPUURL)
			}
			if err := e.initializeGPU(); err != nil {
				e.gpuReady = false
				e.gpuReason = err.Error()
				e.gpuRetryAt = time.Now().Add(10 * time.Second)
				if next.BackendMode == "gpu" {
					return err
				}
			}
		}
	}
	e.cfg = next
	e.speciesTable = makeSpeciesTable(next)
	e.signalWake()
	return nil
}

func (e *Engine) Reset(cfg Config) error {
	e.Pause()
	e.mu.Lock()
	cfg = normalizeConfig(cfg)
	if err := validateConfig(cfg, e.maxCells); err != nil {
		e.mu.Unlock()
		return err
	}
	program := rules.Program{}
	if cfg.RuleEnabled && cfg.ActiveRuleCode != "" {
		compiled, compileErr := rules.Compile(cfg.ActiveRuleCode)
		if compileErr != nil {
			e.mu.Unlock()
			return compileErr
		}
		program = compiled
	}
	err := e.allocateAndSeed(cfg)
	if err != nil {
		e.mu.Unlock()
		return err
	}
	e.ruleProgram = program
	if cfg.BackendMode == "cpu" {
		e.gpuReady = false
		e.gpuReason = ""
	} else if e.gpu != nil && cfg.BackendMode != "cpu" {
		if err := e.initializeGPU(); err != nil {
			e.gpuReady = false
			e.gpuReason = err.Error()
			e.gpuRetryAt = time.Now().Add(10 * time.Second)
			if cfg.BackendMode == "gpu" {
				e.mu.Unlock()
				return err
			}
		}
	}
	e.mu.Unlock()
	return nil
}

func (e *Engine) Cell(id int) (CellInfo, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if id < 0 || id >= len(e.states) {
		return CellInfo{}, ErrCellOutOfRange
	}
	s := e.states[id]
	w := e.weights[id*WeightCount : (id+1)*WeightCount]
	var absSum float64
	minW, maxW := float32(math.MaxFloat32), float32(-math.MaxFloat32)
	for _, v := range w {
		absSum += math.Abs(float64(v))
		if v < minW {
			minW = v
		}
		if v > maxW {
			maxW = v
		}
	}
	first := 64
	if len(w) < first {
		first = len(w)
	}
	return CellInfo{ID: id, Species: s.Species, SpeciesName: e.species(s.Species).Name, WeightLogicalBytes: len(w) * 4, MemoryLogicalBytes: 16 * 4, StateLogicalBytes: 1 + 1 + 4 + 4 + 4 + 16*4, WeightLen: len(w), WeightCap: cap(w), MemoryLen: len(s.Memory), MemoryCap: len(s.Memory), StateArrayLen: len(e.states), StateArrayCap: cap(e.states), CPUArrayShareBytes: len(w) * 4, GPUCopyBytes: len(w) * 2, CellStructBytes: int(unsafe.Sizeof(CellState{})), CPUBackingArrayBytes: uint64(cap(e.weights)) * 4, StateBackingArrayBytes: uint64(cap(e.states)) * uint64(unsafe.Sizeof(CellState{})), X: id % e.cfg.Width, Y: id / e.cfg.Width, Alive: s.Alive, Energy: s.Energy, Stamina: s.Stamina, Age: s.Age,
		Memory: append([]float32(nil), s.Memory[:]...), WeightCount: len(w), MeanAbsWeight: absSum / float64(len(w)),
		MinWeight: minW, MaxWeight: maxW, FirstWeights: append([]float32(nil), w[:first]...)}, nil
}

// Frame is NLF2: 20-byte header followed by alive(0/1), energy(0..255), species(0..7) per cell.
func (e *Engine) Frame() []byte {
	e.mu.RLock()
	defer e.mu.RUnlock()
	buf := make([]byte, 20+len(e.states)*3)
	copy(buf[:4], []byte("NLF2"))
	putU64(buf[4:12], e.generation)
	putU32(buf[12:16], uint32(e.cfg.Width))
	putU32(buf[16:20], uint32(e.cfg.Height))
	for i, s := range e.states {
		off := 20 + i*3
		if s.Alive {
			buf[off] = 1
		}
		energy := clamp01(s.Energy)
		buf[off+1] = byte(energy * 255)
		buf[off+2] = s.Species
	}
	return buf
}

func clamp01(v float32) float32 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
func max32(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}
func min32(a, b float32) float32 {
	if a < b {
		return a
	}
	return b
}
func putU32(b []byte, v uint32) {
	b[0] = byte(v)
	b[1] = byte(v >> 8)
	b[2] = byte(v >> 16)
	b[3] = byte(v >> 24)
}
func putU64(b []byte, v uint64) {
	for i := 0; i < 8; i++ {
		b[i] = byte(v >> (8 * i))
	}
}

type rng struct{ x uint64 }

func newRNG(seed uint64) rng {
	if seed == 0 {
		seed = 0x6a09e667f3bcc909
	}
	return rng{x: seed}
}
func (r *rng) next() uint64 {
	r.x += 0x9e3779b97f4a7c15
	z := r.x
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
func (r *rng) float32() float32 { return float32(r.next()>>40) / float32(1<<24) }

func initNetwork(w []float32, r *rng) {
	w1n := HiddenSize * InputSize
	b1n := HiddenSize
	w2Start := w1n + b1n
	s1 := float32(math.Sqrt(6.0 / float64(InputSize+HiddenSize)))
	s2 := float32(math.Sqrt(6.0 / float64(HiddenSize+OutputSize)))
	for i := 0; i < w1n; i++ {
		w[i] = (r.float32()*2 - 1) * s1
	}
	for i := 0; i < b1n; i++ {
		w[w1n+i] = (r.float32()*2 - 1) * 0.02
	}
	for i := 0; i < OutputSize*HiddenSize; i++ {
		w[w2Start+i] = (r.float32()*2 - 1) * s2
	}
	for i := w2Start + OutputSize*HiddenSize; i < len(w); i++ {
		w[i] = (r.float32()*2 - 1) * 0.02
	}
}
