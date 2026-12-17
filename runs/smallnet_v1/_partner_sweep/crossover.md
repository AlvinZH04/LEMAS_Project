# Partner-reliability sweep — runs/smallnet_v1 (eval seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

Δ = metric(condition) − metric(base), paired by seed, mean ± 95% t half-width. Δ is linear in ε, so a crossover (a partner against whom the condition beats its base) exists only where Δ(0) and Δ(1) differ in sign. ε* is computed from the seed means. `reward` = the agent's own expected payoff; `S_C` = normalized shared score.

**`gs_exact` — cautious partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.004±0.009 | -0.007±0.008 | none (base better everywhere) |
| comp | 0.5 | -0.015±0.006 | -0.016±0.007 | none (base better everywhere) |
| comp | 0.7 | -0.014±0.004 | -0.011±0.003 | none (base better everywhere) |
| comp | 0.9 | -0.019±0.008 | -0.006±0.005 | none (base better everywhere) |
| comp | 1 | -0.027±0.009 | -0.005±0.005 | none (base better everywhere) |
| coop | 0.3 | +0.032±0.003 | +0.013±0.003 | none (cond better everywhere) |
| coop | 0.5 | +0.022±0.002 | +0.012±0.002 | none (cond better everywhere) |
| coop | 0.7 | +0.012±0.001 | -0.002±0.001 | 0.86 (cond better below) |
| coop | 0.9 | +0.006±0.001 | +0.000±0.001 | none (cond better everywhere) |
| coop | 1 | +0.006±0.001 | +0.001±0.001 | none (cond better everywhere) |
| mix0.05 | 0.3 | -0.001±0.005 | -0.001±0.008 | none (base better everywhere) |
| mix0.05 | 0.5 | -0.006±0.003 | -0.008±0.006 | none (base better everywhere) |
| mix0.05 | 0.7 | -0.001±0.001 | -0.005±0.002 | none (base better everywhere) |
| mix0.05 | 0.9 | -0.000±0.001 | -0.002±0.002 | none (base better everywhere) |
| mix0.05 | 1 | -0.001±0.001 | -0.001±0.002 | none (base better everywhere) |
| mix0.1 | 0.3 | +0.006±0.007 | +0.002±0.007 | none (cond better everywhere) |
| mix0.1 | 0.5 | -0.001±0.005 | -0.003±0.007 | none (base better everywhere) |
| mix0.1 | 0.7 | +0.002±0.002 | -0.004±0.002 | 0.26 (cond better below) |
| mix0.1 | 0.9 | +0.001±0.001 | -0.002±0.002 | 0.38 (cond better below) |
| mix0.1 | 1 | +0.000±0.002 | -0.001±0.002 | 0.14 (cond better below) |
| mix0.25 | 0.3 | +0.003±0.007 | +0.002±0.007 | none (cond better everywhere) |
| mix0.25 | 0.5 | +0.002±0.004 | -0.002±0.005 | 0.52 (cond better below) |
| mix0.25 | 0.7 | +0.007±0.001 | -0.004±0.001 | 0.64 (cond better below) |
| mix0.25 | 0.9 | +0.004±0.001 | +0.000±0.001 | none (cond better everywhere) |
| mix0.25 | 1 | +0.004±0.001 | +0.000±0.001 | none (cond better everywhere) |
| mixed | 0.3 | +0.003±0.005 | +0.007±0.005 | none (cond better everywhere) |
| mixed | 0.5 | +0.008±0.002 | +0.001±0.002 | none (cond better everywhere) |
| mixed | 0.7 | +0.010±0.001 | -0.004±0.001 | 0.71 (cond better below) |
| mixed | 0.9 | +0.006±0.001 | +0.000±0.001 | none (cond better everywhere) |
| mixed | 1 | +0.005±0.001 | +0.001±0.001 | none (cond better everywhere) |
| uniform | 0.3 | +0.001±0.006 | -0.001±0.005 | 0.44 (cond better below) |
| uniform | 0.5 | +0.001±0.003 | -0.000±0.003 | 0.79 (cond better below) |
| uniform | 0.7 | +0.002±0.001 | +0.000±0.000 | none (cond better everywhere) |
| uniform | 0.9 | +0.003±0.001 | +0.000±0.000 | none (cond better everywhere) |
| uniform | 1 | +0.004±0.001 | +0.000±0.001 | none (cond better everywhere) |

**`gs_exact` — cautious partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.005±0.003 | -0.016±0.003 | none (base better everywhere) |
| comp | 0.5 | -0.017±0.004 | -0.020±0.003 | none (base better everywhere) |
| comp | 0.7 | -0.017±0.005 | -0.015±0.003 | none (base better everywhere) |
| comp | 0.9 | -0.020±0.009 | -0.008±0.005 | none (base better everywhere) |
| comp | 1 | -0.024±0.009 | -0.006±0.005 | none (base better everywhere) |
| coop | 0.3 | +0.043±0.004 | +0.030±0.003 | none (cond better everywhere) |
| coop | 0.5 | +0.055±0.003 | +0.032±0.002 | none (cond better everywhere) |
| coop | 0.7 | +0.029±0.001 | +0.013±0.001 | none (cond better everywhere) |
| coop | 0.9 | +0.007±0.001 | +0.002±0.001 | none (cond better everywhere) |
| coop | 1 | +0.005±0.001 | +0.001±0.001 | none (cond better everywhere) |
| mix0.05 | 0.3 | +0.001±0.006 | -0.008±0.005 | 0.14 (cond better below) |
| mix0.05 | 0.5 | -0.001±0.007 | -0.007±0.005 | none (base better everywhere) |
| mix0.05 | 0.7 | -0.001±0.003 | -0.006±0.003 | none (base better everywhere) |
| mix0.05 | 0.9 | -0.001±0.001 | -0.002±0.002 | none (base better everywhere) |
| mix0.05 | 1 | -0.001±0.002 | -0.002±0.002 | none (base better everywhere) |
| mix0.1 | 0.3 | +0.008±0.004 | -0.003±0.004 | 0.74 (cond better below) |
| mix0.1 | 0.5 | +0.007±0.006 | -0.000±0.004 | 0.95 (cond better below) |
| mix0.1 | 0.7 | +0.003±0.003 | -0.003±0.002 | 0.50 (cond better below) |
| mix0.1 | 0.9 | +0.000±0.002 | -0.002±0.002 | 0.09 (cond better below) |
| mix0.1 | 1 | -0.000±0.002 | -0.002±0.002 | none (base better everywhere) |
| mix0.25 | 0.3 | +0.021±0.003 | +0.010±0.003 | none (cond better everywhere) |
| mix0.25 | 0.5 | +0.032±0.004 | +0.015±0.002 | none (cond better everywhere) |
| mix0.25 | 0.7 | +0.017±0.002 | +0.005±0.001 | none (cond better everywhere) |
| mix0.25 | 0.9 | +0.005±0.001 | +0.001±0.000 | none (cond better everywhere) |
| mix0.25 | 1 | +0.003±0.001 | +0.000±0.000 | none (cond better everywhere) |
| mixed | 0.3 | +0.039±0.006 | +0.024±0.004 | none (cond better everywhere) |
| mixed | 0.5 | +0.051±0.005 | +0.026±0.003 | none (cond better everywhere) |
| mixed | 0.7 | +0.027±0.002 | +0.009±0.001 | none (cond better everywhere) |
| mixed | 0.9 | +0.007±0.001 | +0.001±0.001 | none (cond better everywhere) |
| mixed | 1 | +0.004±0.001 | +0.001±0.001 | none (cond better everywhere) |
| uniform | 0.3 | +0.002±0.004 | +0.002±0.003 | none (cond better everywhere) |
| uniform | 0.5 | +0.005±0.005 | +0.003±0.003 | none (cond better everywhere) |
| uniform | 0.7 | +0.002±0.002 | +0.001±0.001 | none (cond better everywhere) |
| uniform | 0.9 | +0.003±0.001 | +0.001±0.000 | none (cond better everywhere) |
| uniform | 1 | +0.003±0.001 | +0.000±0.001 | none (cond better everywhere) |

**`gs_exact` — unreliable partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.004±0.009 | +0.008±0.008 | 0.32 (cond better above) |
| comp | 0.5 | -0.015±0.006 | +0.016±0.005 | 0.49 (cond better above) |
| comp | 0.7 | -0.014±0.004 | +0.016±0.003 | 0.46 (cond better above) |
| comp | 0.9 | -0.019±0.008 | +0.030±0.005 | 0.39 (cond better above) |
| comp | 1 | -0.027±0.009 | +0.042±0.006 | 0.39 (cond better above) |
| coop | 0.3 | +0.032±0.003 | +0.015±0.003 | none (cond better everywhere) |
| coop | 0.5 | +0.022±0.002 | +0.010±0.002 | none (cond better everywhere) |
| coop | 0.7 | +0.012±0.001 | +0.000±0.001 | none (cond better everywhere) |
| coop | 0.9 | +0.006±0.001 | -0.005±0.002 | 0.55 (cond better below) |
| coop | 1 | +0.006±0.001 | -0.007±0.003 | 0.49 (cond better below) |
| mix0.05 | 0.3 | -0.001±0.005 | +0.003±0.007 | 0.27 (cond better above) |
| mix0.05 | 0.5 | -0.006±0.003 | +0.010±0.006 | 0.37 (cond better above) |
| mix0.05 | 0.7 | -0.001±0.001 | +0.007±0.004 | 0.07 (cond better above) |
| mix0.05 | 0.9 | -0.000±0.001 | +0.009±0.005 | 0.01 (cond better above) |
| mix0.05 | 1 | -0.001±0.001 | +0.009±0.006 | 0.08 (cond better above) |
| mix0.1 | 0.3 | +0.006±0.007 | +0.008±0.006 | none (cond better everywhere) |
| mix0.1 | 0.5 | -0.001±0.005 | +0.013±0.004 | 0.05 (cond better above) |
| mix0.1 | 0.7 | +0.002±0.002 | +0.008±0.003 | none (cond better everywhere) |
| mix0.1 | 0.9 | +0.001±0.001 | +0.007±0.004 | none (cond better everywhere) |
| mix0.1 | 1 | +0.000±0.002 | +0.007±0.006 | none (cond better everywhere) |
| mix0.25 | 0.3 | +0.003±0.007 | +0.003±0.004 | none (cond better everywhere) |
| mix0.25 | 0.5 | +0.002±0.004 | +0.008±0.003 | none (cond better everywhere) |
| mix0.25 | 0.7 | +0.007±0.001 | +0.001±0.002 | none (cond better everywhere) |
| mix0.25 | 0.9 | +0.004±0.001 | -0.002±0.001 | 0.72 (cond better below) |
| mix0.25 | 1 | +0.004±0.001 | -0.003±0.002 | 0.55 (cond better below) |
| mixed | 0.3 | +0.003±0.005 | -0.003±0.006 | 0.51 (cond better below) |
| mixed | 0.5 | +0.008±0.002 | +0.002±0.004 | none (cond better everywhere) |
| mixed | 0.7 | +0.010±0.001 | -0.003±0.002 | 0.80 (cond better below) |
| mixed | 0.9 | +0.006±0.001 | -0.005±0.002 | 0.55 (cond better below) |
| mixed | 1 | +0.005±0.001 | -0.005±0.002 | 0.48 (cond better below) |
| uniform | 0.3 | +0.001±0.006 | +0.001±0.010 | none (cond better everywhere) |
| uniform | 0.5 | +0.001±0.003 | +0.002±0.006 | none (cond better everywhere) |
| uniform | 0.7 | +0.002±0.001 | +0.000±0.002 | none (cond better everywhere) |
| uniform | 0.9 | +0.003±0.001 | -0.002±0.003 | 0.61 (cond better below) |
| uniform | 1 | +0.004±0.001 | -0.003±0.003 | 0.54 (cond better below) |

**`gs_exact` — unreliable partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.005±0.003 | +0.005±0.002 | 0.54 (cond better above) |
| comp | 0.5 | -0.017±0.004 | +0.009±0.002 | 0.64 (cond better above) |
| comp | 0.7 | -0.017±0.005 | +0.015±0.002 | 0.52 (cond better above) |
| comp | 0.9 | -0.020±0.009 | +0.028±0.005 | 0.41 (cond better above) |
| comp | 1 | -0.024±0.009 | +0.036±0.006 | 0.40 (cond better above) |
| coop | 0.3 | +0.043±0.004 | +0.020±0.002 | none (cond better everywhere) |
| coop | 0.5 | +0.055±0.003 | +0.018±0.002 | none (cond better everywhere) |
| coop | 0.7 | +0.029±0.001 | +0.006±0.001 | none (cond better everywhere) |
| coop | 0.9 | +0.007±0.001 | -0.004±0.002 | 0.62 (cond better below) |
| coop | 1 | +0.005±0.001 | -0.006±0.003 | 0.49 (cond better below) |
| mix0.05 | 0.3 | +0.001±0.006 | +0.007±0.003 | none (cond better everywhere) |
| mix0.05 | 0.5 | -0.001±0.007 | +0.012±0.003 | 0.07 (cond better above) |
| mix0.05 | 0.7 | -0.001±0.003 | +0.010±0.002 | 0.12 (cond better above) |
| mix0.05 | 0.9 | -0.001±0.001 | +0.010±0.004 | 0.12 (cond better above) |
| mix0.05 | 1 | -0.001±0.002 | +0.009±0.005 | 0.14 (cond better above) |
| mix0.1 | 0.3 | +0.008±0.004 | +0.009±0.002 | none (cond better everywhere) |
| mix0.1 | 0.5 | +0.007±0.006 | +0.014±0.003 | none (cond better everywhere) |
| mix0.1 | 0.7 | +0.003±0.003 | +0.011±0.002 | none (cond better everywhere) |
| mix0.1 | 0.9 | +0.000±0.002 | +0.008±0.004 | none (cond better everywhere) |
| mix0.1 | 1 | -0.000±0.002 | +0.007±0.005 | 0.06 (cond better above) |
| mix0.25 | 0.3 | +0.021±0.003 | +0.015±0.001 | none (cond better everywhere) |
| mix0.25 | 0.5 | +0.032±0.004 | +0.021±0.002 | none (cond better everywhere) |
| mix0.25 | 0.7 | +0.017±0.002 | +0.009±0.001 | none (cond better everywhere) |
| mix0.25 | 0.9 | +0.005±0.001 | -0.001±0.001 | 0.90 (cond better below) |
| mix0.25 | 1 | +0.003±0.001 | -0.002±0.001 | 0.61 (cond better below) |
| mixed | 0.3 | +0.039±0.006 | +0.022±0.003 | none (cond better everywhere) |
| mixed | 0.5 | +0.051±0.005 | +0.024±0.002 | none (cond better everywhere) |
| mixed | 0.7 | +0.027±0.002 | +0.007±0.002 | none (cond better everywhere) |
| mixed | 0.9 | +0.007±0.001 | -0.004±0.002 | 0.65 (cond better below) |
| mixed | 1 | +0.004±0.001 | -0.004±0.002 | 0.50 (cond better below) |
| uniform | 0.3 | +0.002±0.004 | -0.001±0.002 | 0.64 (cond better below) |
| uniform | 0.5 | +0.005±0.005 | -0.001±0.002 | 0.88 (cond better below) |
| uniform | 0.7 | +0.002±0.002 | -0.001±0.001 | 0.81 (cond better below) |
| uniform | 0.9 | +0.003±0.001 | -0.002±0.002 | 0.55 (cond better below) |
| uniform | 1 | +0.003±0.001 | -0.003±0.002 | 0.50 (cond better below) |

**`gs_ppo` — cautious partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | +0.001±0.004 | -0.005±0.008 | 0.13 (cond better below) |
| comp | 0.5 | -0.016±0.005 | -0.017±0.003 | none (base better everywhere) |
| comp | 0.7 | -0.022±0.005 | -0.018±0.005 | none (base better everywhere) |
| comp | 0.9 | -0.038±0.009 | -0.009±0.007 | none (base better everywhere) |
| comp | 1 | -0.044±0.011 | -0.007±0.008 | none (base better everywhere) |
| coop | 0.3 | +0.039±0.003 | +0.016±0.003 | none (cond better everywhere) |
| coop | 0.5 | +0.028±0.002 | +0.009±0.002 | none (cond better everywhere) |
| coop | 0.7 | +0.016±0.001 | -0.007±0.001 | 0.70 (cond better below) |
| coop | 0.9 | +0.007±0.001 | +0.000±0.001 | none (cond better everywhere) |
| coop | 1 | +0.008±0.002 | +0.002±0.001 | none (cond better everywhere) |
| mix0.05 | 0.3 | +0.008±0.006 | +0.007±0.010 | none (cond better everywhere) |
| mix0.05 | 0.5 | +0.001±0.007 | -0.003±0.008 | 0.23 (cond better below) |
| mix0.05 | 0.7 | +0.001±0.003 | -0.008±0.002 | 0.12 (cond better below) |
| mix0.05 | 0.9 | -0.000±0.002 | -0.000±0.001 | none (base better everywhere) |
| mix0.05 | 1 | +0.000±0.002 | +0.000±0.001 | none (cond better everywhere) |
| mix0.1 | 0.3 | +0.007±0.004 | +0.003±0.007 | none (cond better everywhere) |
| mix0.1 | 0.5 | +0.004±0.004 | -0.003±0.005 | 0.55 (cond better below) |
| mix0.1 | 0.7 | +0.006±0.003 | -0.009±0.002 | 0.42 (cond better below) |
| mix0.1 | 0.9 | +0.003±0.002 | -0.000±0.001 | 0.93 (cond better below) |
| mix0.1 | 1 | +0.003±0.002 | +0.001±0.001 | none (cond better everywhere) |
| mix0.25 | 0.3 | +0.004±0.007 | +0.004±0.008 | none (cond better everywhere) |
| mix0.25 | 0.5 | +0.005±0.008 | -0.003±0.007 | 0.61 (cond better below) |
| mix0.25 | 0.7 | +0.008±0.005 | -0.007±0.002 | 0.52 (cond better below) |
| mix0.25 | 0.9 | +0.004±0.001 | +0.001±0.001 | none (cond better everywhere) |
| mix0.25 | 1 | +0.006±0.002 | +0.001±0.001 | none (cond better everywhere) |
| mixed | 0.3 | +0.006±0.004 | +0.003±0.004 | none (cond better everywhere) |
| mixed | 0.5 | +0.007±0.003 | -0.000±0.002 | 0.95 (cond better below) |
| mixed | 0.7 | +0.011±0.001 | -0.007±0.001 | 0.62 (cond better below) |
| mixed | 0.9 | +0.006±0.001 | +0.001±0.001 | none (cond better everywhere) |
| mixed | 1 | +0.007±0.001 | +0.002±0.001 | none (cond better everywhere) |
| uniform | 0.3 | +0.002±0.008 | +0.002±0.007 | none (cond better everywhere) |
| uniform | 0.5 | +0.002±0.005 | +0.001±0.005 | none (cond better everywhere) |
| uniform | 0.7 | +0.002±0.001 | +0.000±0.001 | none (cond better everywhere) |
| uniform | 0.9 | +0.002±0.001 | +0.001±0.001 | none (cond better everywhere) |
| uniform | 1 | +0.003±0.002 | +0.002±0.002 | none (cond better everywhere) |

**`gs_ppo` — cautious partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.006±0.008 | -0.015±0.006 | none (base better everywhere) |
| comp | 0.5 | -0.021±0.013 | -0.023±0.008 | none (base better everywhere) |
| comp | 0.7 | -0.025±0.008 | -0.021±0.006 | none (base better everywhere) |
| comp | 0.9 | -0.037±0.008 | -0.010±0.007 | none (base better everywhere) |
| comp | 1 | -0.039±0.008 | -0.007±0.007 | none (base better everywhere) |
| coop | 0.3 | +0.067±0.005 | +0.047±0.004 | none (cond better everywhere) |
| coop | 0.5 | +0.075±0.004 | +0.039±0.002 | none (cond better everywhere) |
| coop | 0.7 | +0.039±0.001 | +0.014±0.001 | none (cond better everywhere) |
| coop | 0.9 | +0.009±0.001 | +0.002±0.001 | none (cond better everywhere) |
| coop | 1 | +0.007±0.001 | +0.002±0.001 | none (cond better everywhere) |
| mix0.05 | 0.3 | +0.009±0.008 | -0.002±0.007 | 0.83 (cond better below) |
| mix0.05 | 0.5 | +0.008±0.010 | -0.002±0.007 | 0.82 (cond better below) |
| mix0.05 | 0.7 | +0.003±0.005 | -0.006±0.002 | 0.33 (cond better below) |
| mix0.05 | 0.9 | -0.001±0.002 | -0.001±0.001 | none (base better everywhere) |
| mix0.05 | 1 | -0.001±0.002 | -0.000±0.001 | none (base better everywhere) |
| mix0.1 | 0.3 | +0.022±0.008 | +0.009±0.007 | none (cond better everywhere) |
| mix0.1 | 0.5 | +0.028±0.010 | +0.010±0.007 | none (cond better everywhere) |
| mix0.1 | 0.7 | +0.015±0.006 | -0.001±0.003 | 0.96 (cond better below) |
| mix0.1 | 0.9 | +0.003±0.002 | +0.000±0.001 | none (cond better everywhere) |
| mix0.1 | 1 | +0.002±0.002 | +0.000±0.001 | none (cond better everywhere) |
| mix0.25 | 0.3 | +0.027±0.009 | +0.014±0.006 | none (cond better everywhere) |
| mix0.25 | 0.5 | +0.033±0.011 | +0.013±0.007 | none (cond better everywhere) |
| mix0.25 | 0.7 | +0.018±0.007 | +0.002±0.003 | none (cond better everywhere) |
| mix0.25 | 0.9 | +0.004±0.001 | +0.001±0.001 | none (cond better everywhere) |
| mix0.25 | 1 | +0.005±0.001 | +0.001±0.001 | none (cond better everywhere) |
| mixed | 0.3 | +0.038±0.006 | +0.024±0.004 | none (cond better everywhere) |
| mixed | 0.5 | +0.048±0.005 | +0.023±0.004 | none (cond better everywhere) |
| mixed | 0.7 | +0.028±0.002 | +0.007±0.002 | none (cond better everywhere) |
| mixed | 0.9 | +0.007±0.001 | +0.002±0.001 | none (cond better everywhere) |
| mixed | 1 | +0.006±0.001 | +0.001±0.001 | none (cond better everywhere) |
| uniform | 0.3 | +0.003±0.007 | +0.004±0.005 | none (cond better everywhere) |
| uniform | 0.5 | +0.006±0.007 | +0.003±0.005 | none (cond better everywhere) |
| uniform | 0.7 | +0.003±0.002 | +0.002±0.002 | none (cond better everywhere) |
| uniform | 0.9 | +0.003±0.001 | +0.001±0.001 | none (cond better everywhere) |
| uniform | 1 | +0.003±0.001 | +0.001±0.001 | none (cond better everywhere) |

**`gs_ppo` — unreliable partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | +0.001±0.004 | +0.009±0.010 | none (cond better everywhere) |
| comp | 0.5 | -0.016±0.005 | +0.015±0.007 | 0.52 (cond better above) |
| comp | 0.7 | -0.022±0.005 | +0.015±0.004 | 0.59 (cond better above) |
| comp | 0.9 | -0.038±0.009 | +0.035±0.007 | 0.52 (cond better above) |
| comp | 1 | -0.044±0.011 | +0.043±0.007 | 0.51 (cond better above) |
| coop | 0.3 | +0.039±0.003 | +0.011±0.004 | none (cond better everywhere) |
| coop | 0.5 | +0.028±0.002 | +0.003±0.003 | none (cond better everywhere) |
| coop | 0.7 | +0.016±0.001 | -0.005±0.002 | 0.77 (cond better below) |
| coop | 0.9 | +0.007±0.001 | -0.007±0.002 | 0.51 (cond better below) |
| coop | 1 | +0.008±0.002 | -0.010±0.003 | 0.44 (cond better below) |
| mix0.05 | 0.3 | +0.008±0.006 | +0.003±0.007 | none (cond better everywhere) |
| mix0.05 | 0.5 | +0.001±0.007 | +0.009±0.005 | none (cond better everywhere) |
| mix0.05 | 0.7 | +0.001±0.003 | +0.005±0.004 | none (cond better everywhere) |
| mix0.05 | 0.9 | -0.000±0.002 | +0.005±0.003 | 0.02 (cond better above) |
| mix0.05 | 1 | +0.000±0.002 | +0.002±0.003 | none (cond better everywhere) |
| mix0.1 | 0.3 | +0.007±0.004 | +0.005±0.006 | none (cond better everywhere) |
| mix0.1 | 0.5 | +0.004±0.004 | +0.010±0.003 | none (cond better everywhere) |
| mix0.1 | 0.7 | +0.006±0.003 | +0.002±0.002 | none (cond better everywhere) |
| mix0.1 | 0.9 | +0.003±0.002 | +0.000±0.002 | none (cond better everywhere) |
| mix0.1 | 1 | +0.003±0.002 | -0.002±0.003 | 0.56 (cond better below) |
| mix0.25 | 0.3 | +0.004±0.007 | -0.001±0.006 | 0.77 (cond better below) |
| mix0.25 | 0.5 | +0.005±0.008 | +0.004±0.002 | none (cond better everywhere) |
| mix0.25 | 0.7 | +0.008±0.005 | -0.002±0.002 | 0.82 (cond better below) |
| mix0.25 | 0.9 | +0.004±0.001 | -0.004±0.002 | 0.51 (cond better below) |
| mix0.25 | 1 | +0.006±0.002 | -0.009±0.003 | 0.41 (cond better below) |
| mixed | 0.3 | +0.006±0.004 | +0.002±0.007 | none (cond better everywhere) |
| mixed | 0.5 | +0.007±0.003 | +0.007±0.005 | none (cond better everywhere) |
| mixed | 0.7 | +0.011±0.001 | -0.002±0.003 | 0.82 (cond better below) |
| mixed | 0.9 | +0.006±0.001 | -0.005±0.003 | 0.54 (cond better below) |
| mixed | 1 | +0.007±0.001 | -0.009±0.003 | 0.45 (cond better below) |
| uniform | 0.3 | +0.002±0.008 | +0.001±0.006 | none (cond better everywhere) |
| uniform | 0.5 | +0.002±0.005 | -0.000±0.004 | 0.84 (cond better below) |
| uniform | 0.7 | +0.002±0.001 | -0.001±0.001 | 0.65 (cond better below) |
| uniform | 0.9 | +0.002±0.001 | -0.004±0.002 | 0.37 (cond better below) |
| uniform | 1 | +0.003±0.002 | -0.006±0.003 | 0.33 (cond better below) |

**`gs_ppo` — unreliable partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.006±0.008 | +0.004±0.004 | 0.59 (cond better above) |
| comp | 0.5 | -0.021±0.013 | +0.009±0.006 | 0.71 (cond better above) |
| comp | 0.7 | -0.025±0.008 | +0.016±0.006 | 0.61 (cond better above) |
| comp | 0.9 | -0.037±0.008 | +0.033±0.006 | 0.52 (cond better above) |
| comp | 1 | -0.039±0.008 | +0.037±0.006 | 0.51 (cond better above) |
| coop | 0.3 | +0.067±0.005 | +0.029±0.002 | none (cond better everywhere) |
| coop | 0.5 | +0.075±0.004 | +0.019±0.001 | none (cond better everywhere) |
| coop | 0.7 | +0.039±0.001 | +0.002±0.002 | none (cond better everywhere) |
| coop | 0.9 | +0.009±0.001 | -0.007±0.002 | 0.58 (cond better below) |
| coop | 1 | +0.007±0.001 | -0.009±0.002 | 0.44 (cond better below) |
| mix0.05 | 0.3 | +0.009±0.008 | +0.009±0.004 | none (cond better everywhere) |
| mix0.05 | 0.5 | +0.008±0.010 | +0.015±0.004 | none (cond better everywhere) |
| mix0.05 | 0.7 | +0.003±0.005 | +0.009±0.001 | none (cond better everywhere) |
| mix0.05 | 0.9 | -0.001±0.002 | +0.007±0.002 | 0.13 (cond better above) |
| mix0.05 | 1 | -0.001±0.002 | +0.004±0.002 | 0.17 (cond better above) |
| mix0.1 | 0.3 | +0.022±0.008 | +0.015±0.004 | none (cond better everywhere) |
| mix0.1 | 0.5 | +0.028±0.010 | +0.020±0.003 | none (cond better everywhere) |
| mix0.1 | 0.7 | +0.015±0.006 | +0.009±0.001 | none (cond better everywhere) |
| mix0.1 | 0.9 | +0.003±0.002 | +0.002±0.002 | none (cond better everywhere) |
| mix0.1 | 1 | +0.002±0.002 | -0.000±0.002 | 0.86 (cond better below) |
| mix0.25 | 0.3 | +0.027±0.009 | +0.017±0.003 | none (cond better everywhere) |
| mix0.25 | 0.5 | +0.033±0.011 | +0.020±0.003 | none (cond better everywhere) |
| mix0.25 | 0.7 | +0.018±0.007 | +0.006±0.002 | none (cond better everywhere) |
| mix0.25 | 0.9 | +0.004±0.001 | -0.003±0.002 | 0.64 (cond better below) |
| mix0.25 | 1 | +0.005±0.001 | -0.006±0.002 | 0.43 (cond better below) |
| mixed | 0.3 | +0.038±0.006 | +0.021±0.002 | none (cond better everywhere) |
| mixed | 0.5 | +0.048±0.005 | +0.024±0.002 | none (cond better everywhere) |
| mixed | 0.7 | +0.028±0.002 | +0.006±0.002 | none (cond better everywhere) |
| mixed | 0.9 | +0.007±0.001 | -0.004±0.003 | 0.63 (cond better below) |
| mixed | 1 | +0.006±0.001 | -0.007±0.002 | 0.46 (cond better below) |
| uniform | 0.3 | +0.003±0.007 | +0.000±0.003 | none (cond better everywhere) |
| uniform | 0.5 | +0.006±0.007 | -0.001±0.003 | 0.88 (cond better below) |
| uniform | 0.7 | +0.003±0.002 | -0.001±0.001 | 0.67 (cond better below) |
| uniform | 0.9 | +0.003±0.001 | -0.004±0.002 | 0.40 (cond better below) |
| uniform | 1 | +0.003±0.001 | -0.005±0.002 | 0.34 (cond better below) |

