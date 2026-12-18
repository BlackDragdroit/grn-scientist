# Science notes — what the implementation needs to get right

Companion to `BUILD_PLAN.md`. Scope: a **simulated dynamical system** of 12 abstract
nodes. No sequences, no laboratory protocols, no organism-specific data. This file
exists so the maths in the simulator and the inference step are correct.

---

## 1. What is being modelled

A regulatory network: nodes whose output influences the production rate of other
nodes. Each node has an **input side** (which other nodes regulate it, and whether
they push it up or down) and an **output side** (its own level, which feeds into the
nodes it regulates).

Two edge signs:
- **activator** — raises the target's production rate
- **repressor** — lowers it

The task is to recover that signed, directed edge set from perturbation experiments.

---

## 2. Why the response curve is sigmoid

Single binding event, concentration x against threshold K:

```
f = x / (K + x)
```

Hyperbolic — saturating, no threshold.

With cooperativity (effective exponent n > 1):

```
f = x**n / (K**n + x**n)        # Hill function
```

Sigmoid for n > 1: near zero below K, near maximum above K, sharpening as n grows.
**This is what makes the system behave like a switch rather than a dial, and it is
what makes the inference problem non-trivial** (see §6).

Notes:
- n is an effective fitted parameter, not a count. Non-integer values are normal.
- n = 1 (no cooperativity) is a legitimate case and gives no threshold behaviour.

Combining several inputs on one node gives logic: both required = AND, either
sufficient = OR, one positive and one negative = AND NOT.

---

## 3. Dynamics, and where the time constants come from

```
dx_i/dt = beta_i * f_i(x) - gamma_i * x_i
```

Production (max rate beta times combined input occupancy) minus removal (gamma).

**Steady state:** `x_i* = beta_i * f_i(x) / gamma_i`

**Response time**, for a step from zero with f held constant (beta' = beta*f):

```
x(t) = (beta'/gamma) * (1 - exp(-gamma*t))
half of steady state:  1 - exp(-gamma*t) = 1/2  ->  t_half = ln2 / gamma
```

**beta drops out.** Stronger production gives a higher level, not a faster one.
Speed is set entirely by the removal rate.

**This is the single most important fact for the inference step.** It is why a time
series can separate a direct edge from an indirect path: in a chain A -> B -> C,
B moves on its own ln2/gamma_B and C necessarily lags behind it.

Add a short dead time before any perturbation takes effect — real systems do not
respond instantaneously, and it makes the ordering signal more realistic.

---

## 4. What the perturbations do

**The lever is a node's level, not individual interactions.** You cannot selectively
disable one edge. You set the source node's value and the Hill function translates
that into effect on its targets.

- **clamp to zero:** `beta_i = 0`, `x_i = 0`, held. Structurally this removes the
  node *and every edge leaving it*; whatever regulates that node becomes irrelevant.
- **clamp high:** `x_i = x_max`, bypassing its own production. Forces the node
  regardless of its own inputs.
- **double:** both applied simultaneously — one experiment, two perturbations.

**Every experiment starts from a fresh system at the baseline state.** State does not
carry across experiments. Reset before each one.

---

## 5. Why perturbation beats observation

Observing co-movement gives correlation. Forcing a node and watching what follows
gives direction. That is why clamping is the primitive rather than passive
measurement.

**Direct vs indirect:** in A -> B -> C, clamping A changes both B and C. Only the
time series separates them, via the lag in §3. This is why the time-series
experiment must cost more credits than an endpoint measurement — it buys causal
ordering.

---

## 6. Why the nonlinearity is the whole difficulty

If every edge were linear, the network would be a matrix recoverable by linear
algebra from a handful of perturbations, and no search strategy would be needed.

Because the edges saturate, **a perturbation only informs you about the network near
the current operating point.** A node sitting deep in saturation looks disconnected
from the baseline state. A map fitted from experiments near one attractor can
mispredict behaviour near the other.

Two consequences for the implementation:
- the simulator should contain at least one edge deep in saturation, so this failure
  mode is actually present
- an intervention that looks optimal on the fitted map can fail on the real system —
  which is why planning samples across plausible networks rather than trusting a
  point estimate

---

## 7. States are attractors

The network is a dynamical system with **attractors** — stable configurations it
settles into and remains in. The two states of interest are two such attractors.
An intervention is a push large enough to cross from one basin into the other.

**The push can be transient.** Once the system falls into the target basin, its own
feedback holds it there; the clamp does not have to be maintained. Releasing the
clamp and showing the system stays put is a real property of the dynamics, not a
trick.

**Guaranteeing two attractors exist:** build the network around a toggle switch —
two nodes that mutually repress, with n > 1. A random network usually will *not* be
bistable. Verify both attractors are stable at generation time and regenerate if not.

---

## 8. Simulator checklist

```
dx_i/dt = beta_i * f_i(x) - gamma_i * x_i
```

- `f_i` combines regulators of i: activator j contributes `x_j**n/(K**n + x_j**n)`,
  repressor j contributes `K**n/(K**n + x_j**n)`, combined multiplicatively.
  No regulators -> f_i = 1.
- Forward Euler, dt ~0.01, integrate to `max|dx/dt| < tol` or a step cap.
- 12 nodes, ~15-20 edges, toggle-switch core on nodes 0 and 1.
- Gaussian measurement noise, sigma ~5% of dynamic range. **Export sigma from one
  place** — the inference likelihood must use the same value.
- Short dead time before perturbations take effect.
- At least one saturated edge.
- Both attractors verified stable at generation.
