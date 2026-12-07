# gps-ins-ekf-fusion

A small, self-contained simulation of **loosely-coupled GPS/INS sensor fusion in 2D with an
Extended Kalman Filter**, written in plain Python + NumPy. It drives a virtual vehicle around a
1.6 km route, produces a noisy 100 Hz IMU stream and a 1 Hz GPS stream (including a 30 s satellite
outage), and then estimates the trajectory twice: once by integrating the IMU alone (dead reckoning)
and once by fusing it with GPS in an EKF.

The point is the contrast. Dead reckoning starts on the true path and then curves away, ending more
than a kilometre off after two minutes, because nothing ever observes its biases. The filter, which
never sees the biases either, infers them from GPS residuals and stays within a few metres — through
the outage as well.

![Trajectory: truth, EKF and dead reckoning](docs/trajectory.png)

| | dead reckoning | EKF (GPS + IMU) |
|---|---|---|
| position RMSE | 451.44 m | **3.35 m** |
| final position error | 1240.93 m | **1.32 m** |
| heading RMSE | diverges | **1.35°** |

Everything is reproducible: one seed, one config dataclass, no hidden state.

## Features

- **6-state INS model** — position, speed, heading, accelerometer bias, gyro bias.
- **Physically consistent simulator** — ground truth is integrated at 1 kHz with the *same*
  mechanization the filter uses, so the IMU data differs from truth only by the injected noise and
  biases. A test verifies that a noise-free IMU integrates back to the true trajectory.
- **Analytic Jacobians** — `F` and the noise-input matrix `B` are derived by hand and checked
  against central finite differences in the test suite (agreement to ~1e-9).
- **Process noise from first principles** — `Q` is built by pushing the IMU measurement noise
  through `B`, so there are no hand-tuned magic numbers.
- **Joseph-form covariance update** — keeps `P` symmetric and positive definite over thousands of
  updates.
- **Statistical consistency checks** — NEES with chi-square bounds and per-fix NIS, so you can see
  whether the filter's uncertainty is honest, not just whether the estimate is close.
- **Five figures** rendered headlessly (Agg) into `docs/`, plus a CLI with a metric table.
- **103 unit and integration tests**; nothing depends on wall-clock time, and every random draw is
  seeded.

## How it works

### State and mechanization

The vehicle is modelled as a unicycle: it always moves along its heading, so a scalar speed is
enough and the accelerometer only measures longitudinal specific force.

```
x = [ p_x, p_y, v, psi, b_a, b_g ]^T
```

with the continuous-time model

```
p_x_dot = v cos(psi)      v_dot   = a_m - b_a
p_y_dot = v sin(psi)      psi_dot = w_m - b_g
b_a_dot = n_ba            b_g_dot = n_bg
```

Each IMU sample propagates the state over `dt` with the midpoint rule, which is exact for a
constant-rate turn and second-order accurate otherwise:

```
psi_mid = psi + 0.5 (w_m - b_g) dt
d       = v dt + 0.5 (a_m - b_a) dt^2
p      <- p + d [cos(psi_mid), sin(psi_mid)]
v      <- v + (a_m - b_a) dt
psi    <- wrap(psi + (w_m - b_g) dt)
```

`d` is evaluated at the mid-step heading, so a full circle closes on itself (tested to 2 cm over
188 m of arc).

### Filter

Between fixes the covariance is propagated with the discrete Jacobian `F = df/dx`:

```
P- = F P F^T + Q
```

`Q` is not hand-tuned. The per-sample IMU noise is mapped through `B = df/d[a_m, w_m]`, the Jacobian
with respect to the measurements themselves:

```
Q = B diag(sigma_a^2, sigma_w^2) B^T + diag(0, 0, 0, 0, sigma_ba^2 dt, sigma_bg^2 dt)
```

so the position rows of `Q` contain the `0.5 dt^2 cos(psi)` terms that the mechanization actually
produces. A GPS fix is an absolute position measurement, `H = [I_2 | 0]`:

```
S  = H P- H^T + R          (2x2, R = sigma_gps^2 I)
K  = P- H^T S^-1
x+ = x- + K (z - H x-)
P+ = (I - K H) P- (I - K H)^T + K R K^T        <- Joseph form
```

Heading is wrapped back into `[-pi, pi)` after every step; without that, the linear part of the
filter would try to average 179° and -179° into 0°.

### Why the biases become observable

Neither bias is measured. But a gyro bias integrates into a heading error, a heading error turns
into a *cross-track* position error, and GPS sees cross-track error directly — so a turn makes
`b_g` strongly observable. Likewise `b_a` biases the speed, and a speed error shows up as an
along-track position ramp. Both converge within ~35 s of driving, and the plots show the estimate
entering its own 3σ band and staying there.

### Consistency

Being close to the truth is not enough — the filter must also know how uncertain it is. The
normalised estimation error squared

```
NEES = e^T P^-1 e ,      E[NEES] = 2   (2 position degrees of freedom)
```

is compared against the 95 % chi-square band `[0.05, 5.99]`, and the per-fix NIS against
`E[NIS] = 2`. On the default run: mean NEES **2.60**, mean NIS **1.98**, 94.6 % of samples inside
the band — slightly optimistic, but honest.

## Project structure

```
gps-ins-ekf-fusion/
├── src/gps_ins_ekf/
│   ├── config.py      # every scenario and tuning parameter, in one frozen dataclass
│   ├── mathutils.py   # angle wrapping, smooth pulse profiles
│   ├── ins.py         # mechanization, analytic Jacobians, process noise, DeadReckoner
│   ├── ekf.py         # predict / GPS update, Joseph form, NIS
│   ├── simulate.py    # truth trajectory + IMU and GPS error models
│   ├── runner.py      # runs both estimators over one dataset
│   ├── metrics.py     # RMSE, NEES, NIS, chi-square bounds
│   ├── plots.py       # the five figures (matplotlib, Agg backend)
│   └── cli.py         # demo entry point
├── tests/             # 103 tests: Jacobians, kinematics, filter maths, pipeline, CLI
├── docs/              # rendered figures referenced by this README
└── .github/workflows/ci.yml
```

## Install and run

Requires [uv](https://docs.astral.sh/uv/) (or Python ≥ 3.12 with `pip install -e .`).

```bash
uv sync                       # creates .venv and installs numpy + matplotlib
uv run gps-ins-ekf            # full 120 s demo, writes docs/*.png
```

Options:

```bash
uv run gps-ins-ekf --duration 60 --seed 3
uv run gps-ins-ekf --no-outage --q-scale 4
uv run gps-ins-ekf --no-plots --quiet
```

`--q-scale` inflates the filter's process noise (1.0 means "the filter is told the true noise
level"). `python -m gps_ins_ekf` works as well.

## Test

```bash
uv run pytest
```

## Sample output

Real output of `uv run gps-ins-ekf` (seed 7, 120 s, GPS outage 45–75 s):

```
gps-ins-ekf-fusion -- loosely-coupled GPS/INS EKF (2D)
----------------------------------------------------------
duration                                       120 s
IMU / GPS rate                         100 Hz / 1 Hz
GPS fixes used                                    89
dead-reckoning position RMSE                451.44 m
EKF position RMSE                             3.35 m
error reduction                               99.3 %
DR final position error                    1240.93 m
EKF final position error                      1.32 m
EKF speed RMSE                             0.536 m/s
EKF heading RMSE                            1.35 deg
EKF accel-bias final error             +0.0006 m/s^2
EKF gyro-bias final error             -2.3e-05 rad/s
mean position NEES                    2.60 (ideal 2)
NEES inside 95% band                          94.6 %
mean NIS per fix                      1.98 (ideal 2)
samples processed                              12000
----------------------------------------------------------
processing time: 0.62 s for 12000 IMU samples
figures written to:
  docs/trajectory.png
  docs/position_error.png
  docs/velocity_heading_error.png
  docs/bias_estimates.png
  docs/consistency.png
```

## Results

**Position error.** The ±3σ band widens exactly where it should — across the outage — and collapses
again when fixes return. On a log scale the gap between the two estimators is three orders of
magnitude.

![Position error with 3-sigma bounds](docs/position_error.png)

**Speed and heading.** The speed error is largest right after start-up, while the accelerometer bias
is still unknown; heading drifts slowly during the outage because only the gyro is watching.

![Speed and heading error](docs/velocity_heading_error.png)

**Bias estimation.** Both biases start unknown (the initial belief is zero-mean) and converge to the
truth within about 35 s, without ever being measured directly.

![Bias estimates](docs/bias_estimates.png)

**Consistency.** NEES against its 95 % chi-square band.

![NEES consistency](docs/consistency.png)

## Limitations and future work

- **2D only.** No altitude, roll, pitch, Earth rotation, transport rate, or gravity model. A real
  system needs a 15-state (or error-state) 3D INS with attitude as a rotation matrix or quaternion.
- **Single-axis accelerometer.** The unicycle assumption removes lateral specific force and
  therefore the accelerometer's cross-axis information. A real vehicle also has a lateral
  accelerometer and a non-holonomic constraint (zero lateral velocity) worth fusing.
- **White, uncorrelated GPS errors.** Real GPS has multipath and slowly varying ionospheric error;
  a coloured-noise or correlated-measurement model would make the covariance more honest.
- **Slightly optimistic covariance.** Mean NEES is 2.60 against an ideal of 2.00. The mismatch comes
  from the discretisation gap between the 1 kHz truth and the 100 Hz mechanization plus unmodelled
  correlation; inflating `Q` (`--q-scale`) is the crude remedy, and Schwarm–Schuster or adaptive
  fading-memory variants are the principled ones.
- **No fault detection or outlier rejection.** A single bad fix is trusted completely; chi-square
  innovation gating and RTS smoothing are the obvious next steps.
- **Truth and filter share the same model.** This is deliberate — it isolates estimator quality — but
  it means these numbers are a best case, not a validation against real sensor data.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Cem C.
