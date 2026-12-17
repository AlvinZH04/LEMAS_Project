# Partner-reliability sweep — runs/llm_v2 (eval seeds [0, 1, 2])

Δ = metric(condition) − metric(base), paired by seed, mean ± 95% t half-width. Δ is linear in ε, so a crossover (a partner against whom the condition beats its base) exists only where Δ(0) and Δ(1) differ in sign. ε* is computed from the seed means. `reward` = the agent's own expected payoff; `S_C` = normalized shared score.

**`q06gs` — cautious partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.035±0.021 | -0.017±0.024 | none (base better everywhere) |
| comp | 0.5 | -0.054±0.031 | -0.034±0.033 | none (base better everywhere) |
| comp | 0.7 | -0.071±0.065 | -0.042±0.014 | none (base better everywhere) |
| comp | 0.9 | -0.095±0.076 | -0.058±0.042 | none (base better everywhere) |
| comp | 1 | -0.107±0.073 | -0.071±0.056 | none (base better everywhere) |
| coop | 0.3 | +0.014±0.009 | -0.040±0.023 | 0.26 (cond better below) |
| coop | 0.5 | +0.006±0.007 | -0.022±0.012 | 0.21 (cond better below) |
| coop | 0.7 | +0.008±0.005 | -0.005±0.010 | 0.62 (cond better below) |
| coop | 0.9 | +0.020±0.008 | +0.006±0.007 | none (cond better everywhere) |
| coop | 1 | +0.040±0.006 | +0.009±0.006 | none (cond better everywhere) |
| mix0.1 | 0.3 | -0.023±0.012 | -0.001±0.043 | none (base better everywhere) |
| mix0.1 | 0.5 | -0.021±0.004 | -0.020±0.014 | none (base better everywhere) |
| mix0.1 | 0.7 | -0.004±0.010 | -0.015±0.006 | none (base better everywhere) |
| mix0.1 | 0.9 | +0.004±0.017 | +0.001±0.010 | none (cond better everywhere) |
| mix0.1 | 1 | +0.022±0.018 | +0.005±0.010 | none (cond better everywhere) |
| mixed | 0.3 | -0.026±0.012 | -0.011±0.036 | none (base better everywhere) |
| mixed | 0.5 | -0.020±0.016 | -0.025±0.017 | none (base better everywhere) |
| mixed | 0.7 | +0.002±0.010 | -0.013±0.005 | 0.14 (cond better below) |
| mixed | 0.9 | +0.015±0.005 | +0.005±0.005 | none (cond better everywhere) |
| mixed | 1 | +0.036±0.004 | +0.008±0.007 | none (cond better everywhere) |
| uniform | 0.3 | -0.004±0.024 | +0.008±0.017 | 0.31 (cond better above) |
| uniform | 0.5 | +0.007±0.015 | +0.000±0.012 | none (cond better everywhere) |
| uniform | 0.7 | +0.014±0.007 | +0.001±0.010 | none (cond better everywhere) |
| uniform | 0.9 | +0.016±0.009 | +0.005±0.005 | none (cond better everywhere) |
| uniform | 1 | +0.025±0.014 | +0.007±0.002 | none (cond better everywhere) |

**`q06gs` — cautious partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.015±0.014 | +0.002±0.020 | 0.87 (cond better above) |
| comp | 0.5 | -0.041±0.036 | -0.016±0.032 | none (base better everywhere) |
| comp | 0.7 | -0.064±0.065 | -0.034±0.018 | none (base better everywhere) |
| comp | 0.9 | -0.083±0.065 | -0.051±0.036 | none (base better everywhere) |
| comp | 1 | -0.085±0.054 | -0.056±0.045 | none (base better everywhere) |
| coop | 0.3 | +0.043±0.053 | +0.002±0.036 | none (cond better everywhere) |
| coop | 0.5 | +0.040±0.040 | -0.000±0.019 | 1.00 (cond better below) |
| coop | 0.7 | +0.023±0.014 | +0.004±0.006 | none (cond better everywhere) |
| coop | 0.9 | +0.022±0.004 | +0.008±0.010 | none (cond better everywhere) |
| coop | 1 | +0.035±0.002 | +0.009±0.007 | none (cond better everywhere) |
| mix0.1 | 0.3 | +0.009±0.035 | +0.016±0.024 | none (cond better everywhere) |
| mix0.1 | 0.5 | +0.014±0.025 | +0.007±0.020 | none (cond better everywhere) |
| mix0.1 | 0.7 | +0.013±0.014 | -0.000±0.006 | 0.97 (cond better below) |
| mix0.1 | 0.9 | +0.004±0.012 | +0.002±0.011 | none (cond better everywhere) |
| mix0.1 | 1 | +0.016±0.013 | +0.004±0.010 | none (cond better everywhere) |
| mixed | 0.3 | +0.007±0.028 | +0.010±0.024 | none (cond better everywhere) |
| mixed | 0.5 | +0.018±0.026 | +0.005±0.014 | none (cond better everywhere) |
| mixed | 0.7 | +0.020±0.004 | +0.002±0.009 | none (cond better everywhere) |
| mixed | 0.9 | +0.016±0.004 | +0.007±0.007 | none (cond better everywhere) |
| mixed | 1 | +0.031±0.002 | +0.008±0.007 | none (cond better everywhere) |
| uniform | 0.3 | -0.002±0.012 | +0.005±0.008 | 0.27 (cond better above) |
| uniform | 0.5 | +0.004±0.022 | +0.000±0.002 | none (cond better everywhere) |
| uniform | 0.7 | +0.014±0.014 | +0.000±0.003 | none (cond better everywhere) |
| uniform | 0.9 | +0.015±0.008 | +0.005±0.005 | none (cond better everywhere) |
| uniform | 1 | +0.021±0.010 | +0.007±0.003 | none (cond better everywhere) |

**`q06gs` — unreliable partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.035±0.021 | +0.003±0.015 | 0.92 (cond better above) |
| comp | 0.5 | -0.054±0.031 | +0.030±0.018 | 0.64 (cond better above) |
| comp | 0.7 | -0.071±0.065 | +0.058±0.022 | 0.55 (cond better above) |
| comp | 0.9 | -0.095±0.076 | +0.088±0.027 | 0.52 (cond better above) |
| comp | 1 | -0.107±0.073 | +0.100±0.016 | 0.52 (cond better above) |
| coop | 0.3 | +0.014±0.009 | -0.020±0.024 | 0.40 (cond better below) |
| coop | 0.5 | +0.006±0.007 | -0.022±0.030 | 0.21 (cond better below) |
| coop | 0.7 | +0.008±0.005 | -0.017±0.018 | 0.32 (cond better below) |
| coop | 0.9 | +0.020±0.008 | -0.027±0.018 | 0.42 (cond better below) |
| coop | 1 | +0.040±0.006 | -0.046±0.012 | 0.47 (cond better below) |
| mix0.1 | 0.3 | -0.023±0.012 | -0.010±0.026 | none (base better everywhere) |
| mix0.1 | 0.5 | -0.021±0.004 | -0.004±0.020 | none (base better everywhere) |
| mix0.1 | 0.7 | -0.004±0.010 | -0.005±0.007 | none (base better everywhere) |
| mix0.1 | 0.9 | +0.004±0.017 | -0.008±0.008 | 0.36 (cond better below) |
| mix0.1 | 1 | +0.022±0.018 | -0.022±0.002 | 0.49 (cond better below) |
| mixed | 0.3 | -0.026±0.012 | -0.019±0.010 | none (base better everywhere) |
| mixed | 0.5 | -0.020±0.016 | -0.017±0.012 | none (base better everywhere) |
| mixed | 0.7 | +0.002±0.010 | -0.018±0.008 | 0.10 (cond better below) |
| mixed | 0.9 | +0.015±0.005 | -0.023±0.015 | 0.39 (cond better below) |
| mixed | 1 | +0.036±0.004 | -0.040±0.012 | 0.47 (cond better below) |
| uniform | 0.3 | -0.004±0.024 | -0.019±0.011 | none (base better everywhere) |
| uniform | 0.5 | +0.007±0.015 | -0.019±0.006 | 0.26 (cond better below) |
| uniform | 0.7 | +0.014±0.007 | -0.017±0.009 | 0.44 (cond better below) |
| uniform | 0.9 | +0.016±0.009 | -0.020±0.016 | 0.45 (cond better below) |
| uniform | 1 | +0.025±0.014 | -0.026±0.014 | 0.48 (cond better below) |

**`q06gs` — unreliable partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.015±0.014 | +0.005±0.010 | 0.76 (cond better above) |
| comp | 0.5 | -0.041±0.036 | +0.025±0.002 | 0.63 (cond better above) |
| comp | 0.7 | -0.064±0.065 | +0.056±0.016 | 0.54 (cond better above) |
| comp | 0.9 | -0.083±0.065 | +0.076±0.025 | 0.52 (cond better above) |
| comp | 1 | -0.085±0.054 | +0.078±0.017 | 0.52 (cond better above) |
| coop | 0.3 | +0.043±0.053 | +0.014±0.013 | none (cond better everywhere) |
| coop | 0.5 | +0.040±0.040 | +0.002±0.015 | none (cond better everywhere) |
| coop | 0.7 | +0.023±0.014 | -0.015±0.015 | 0.61 (cond better below) |
| coop | 0.9 | +0.022±0.004 | -0.028±0.016 | 0.44 (cond better below) |
| coop | 1 | +0.035±0.002 | -0.041±0.011 | 0.46 (cond better below) |
| mix0.1 | 0.3 | +0.009±0.035 | +0.010±0.016 | none (cond better everywhere) |
| mix0.1 | 0.5 | +0.014±0.025 | +0.012±0.017 | none (cond better everywhere) |
| mix0.1 | 0.7 | +0.013±0.014 | +0.003±0.012 | none (cond better everywhere) |
| mix0.1 | 0.9 | +0.004±0.012 | -0.005±0.007 | 0.44 (cond better below) |
| mix0.1 | 1 | +0.016±0.013 | -0.017±0.004 | 0.48 (cond better below) |
| mixed | 0.3 | +0.007±0.028 | +0.008±0.011 | none (cond better everywhere) |
| mixed | 0.5 | +0.018±0.026 | +0.003±0.012 | none (cond better everywhere) |
| mixed | 0.7 | +0.020±0.004 | -0.011±0.005 | 0.63 (cond better below) |
| mixed | 0.9 | +0.016±0.004 | -0.021±0.013 | 0.43 (cond better below) |
| mixed | 1 | +0.031±0.002 | -0.035±0.011 | 0.47 (cond better below) |
| uniform | 0.3 | -0.002±0.012 | -0.002±0.005 | none (base better everywhere) |
| uniform | 0.5 | +0.004±0.022 | -0.008±0.004 | 0.31 (cond better below) |
| uniform | 0.7 | +0.014±0.014 | -0.016±0.009 | 0.47 (cond better below) |
| uniform | 0.9 | +0.015±0.008 | -0.019±0.013 | 0.45 (cond better below) |
| uniform | 1 | +0.021±0.010 | -0.022±0.009 | 0.49 (cond better below) |

**`q06gsppo` — cautious partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.050±0.015 | -0.042±0.004 | none (base better everywhere) |
| comp | 0.5 | -0.083±0.122 | -0.061±0.043 | none (base better everywhere) |
| comp | 0.7 | -0.118±0.261 | -0.062±0.168 | none (base better everywhere) |
| comp | 0.9 | -0.152±0.338 | -0.062±0.249 | none (base better everywhere) |
| comp | 1 | -0.159±0.358 | -0.068±0.270 | none (base better everywhere) |
| coop | 0.3 | +0.015±0.031 | -0.048±0.021 | 0.24 (cond better below) |
| coop | 0.5 | +0.005±0.004 | -0.025±0.011 | 0.17 (cond better below) |
| coop | 0.7 | +0.007±0.007 | -0.004±0.017 | 0.63 (cond better below) |
| coop | 0.9 | +0.020±0.005 | +0.006±0.026 | none (cond better everywhere) |
| coop | 1 | +0.040±0.026 | +0.009±0.031 | none (cond better everywhere) |
| mixed | 0.3 | -0.030±0.001 | -0.018±0.076 | none (base better everywhere) |
| mixed | 0.5 | -0.017±0.009 | -0.024±0.021 | none (base better everywhere) |
| mixed | 0.7 | +0.006±0.062 | -0.011±0.012 | 0.35 (cond better below) |
| mixed | 0.9 | +0.015±0.029 | +0.005±0.014 | none (cond better everywhere) |
| mixed | 1 | +0.034±0.059 | +0.008±0.017 | none (cond better everywhere) |

**`q06gsppo` — cautious partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.031±0.038 | -0.019±0.003 | none (base better everywhere) |
| comp | 0.5 | -0.081±0.174 | -0.050±0.056 | none (base better everywhere) |
| comp | 0.7 | -0.115±0.237 | -0.058±0.139 | none (base better everywhere) |
| comp | 0.9 | -0.133±0.267 | -0.056±0.202 | none (base better everywhere) |
| comp | 1 | -0.127±0.263 | -0.056±0.209 | none (base better everywhere) |
| coop | 0.3 | +0.035±0.146 | -0.007±0.095 | 0.83 (cond better below) |
| coop | 0.5 | +0.035±0.127 | -0.004±0.077 | 0.90 (cond better below) |
| coop | 0.7 | +0.021±0.045 | +0.003±0.051 | none (cond better everywhere) |
| coop | 0.9 | +0.021±0.014 | +0.008±0.036 | none (cond better everywhere) |
| coop | 1 | +0.034±0.010 | +0.009±0.033 | none (cond better everywhere) |
| mixed | 0.3 | -0.007±0.050 | -0.003±0.096 | none (base better everywhere) |
| mixed | 0.5 | +0.008±0.078 | -0.005±0.084 | 0.63 (cond better below) |
| mixed | 0.7 | +0.019±0.066 | -0.001±0.000 | 0.97 (cond better below) |
| mixed | 0.9 | +0.015±0.029 | +0.006±0.011 | none (cond better everywhere) |
| mixed | 1 | +0.027±0.053 | +0.007±0.010 | none (cond better everywhere) |

**`q06gsppo` — unreliable partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.050±0.015 | +0.004±0.014 | 0.92 (cond better above) |
| comp | 0.5 | -0.083±0.122 | +0.037±0.076 | 0.69 (cond better above) |
| comp | 0.7 | -0.118±0.261 | +0.068±0.144 | 0.64 (cond better above) |
| comp | 0.9 | -0.152±0.338 | +0.092±0.158 | 0.62 (cond better above) |
| comp | 1 | -0.159±0.358 | +0.098±0.190 | 0.62 (cond better above) |
| coop | 0.3 | +0.015±0.031 | -0.017±0.069 | 0.47 (cond better below) |
| coop | 0.5 | +0.005±0.004 | -0.024±0.084 | 0.17 (cond better below) |
| coop | 0.7 | +0.007±0.007 | -0.020±0.058 | 0.26 (cond better below) |
| coop | 0.9 | +0.020±0.005 | -0.030±0.055 | 0.40 (cond better below) |
| coop | 1 | +0.040±0.026 | -0.048±0.037 | 0.45 (cond better below) |
| mixed | 0.3 | -0.030±0.001 | -0.014±0.008 | none (base better everywhere) |
| mixed | 0.5 | -0.017±0.009 | -0.015±0.028 | none (base better everywhere) |
| mixed | 0.7 | +0.006±0.062 | -0.020±0.014 | 0.23 (cond better below) |
| mixed | 0.9 | +0.015±0.029 | -0.026±0.023 | 0.36 (cond better below) |
| mixed | 1 | +0.034±0.059 | -0.041±0.013 | 0.45 (cond better below) |

**`q06gsppo` — unreliable partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | -0.031±0.038 | -0.002±0.020 | none (base better everywhere) |
| comp | 0.5 | -0.081±0.174 | +0.021±0.024 | 0.80 (cond better above) |
| comp | 0.7 | -0.115±0.237 | +0.057±0.101 | 0.67 (cond better above) |
| comp | 0.9 | -0.133±0.267 | +0.080±0.131 | 0.63 (cond better above) |
| comp | 1 | -0.127±0.263 | +0.078±0.147 | 0.62 (cond better above) |
| coop | 0.3 | +0.035±0.146 | +0.012±0.019 | none (cond better everywhere) |
| coop | 0.5 | +0.035±0.127 | +0.000±0.040 | none (cond better everywhere) |
| coop | 0.7 | +0.021±0.045 | -0.019±0.058 | 0.53 (cond better below) |
| coop | 0.9 | +0.021±0.014 | -0.030±0.066 | 0.41 (cond better below) |
| coop | 1 | +0.034±0.010 | -0.042±0.040 | 0.45 (cond better below) |
| mixed | 0.3 | -0.007±0.050 | +0.003±0.006 | 0.65 (cond better above) |
| mixed | 0.5 | +0.008±0.078 | -0.002±0.036 | 0.81 (cond better below) |
| mixed | 0.7 | +0.019±0.066 | -0.016±0.000 | 0.54 (cond better below) |
| mixed | 0.9 | +0.015±0.029 | -0.024±0.015 | 0.39 (cond better below) |
| mixed | 1 | +0.027±0.053 | -0.034±0.005 | 0.44 (cond better below) |

**`q06raw` — cautious partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | +0.103±0.008 | +0.136±0.014 | none (cond better everywhere) |
| comp | 0.5 | +0.091±0.009 | +0.108±0.015 | none (cond better everywhere) |
| comp | 0.7 | +0.093±0.020 | +0.078±0.007 | none (cond better everywhere) |
| comp | 0.9 | +0.111±0.033 | +0.074±0.022 | none (cond better everywhere) |
| comp | 1 | +0.120±0.040 | +0.079±0.028 | none (cond better everywhere) |
| coop | 0.3 | +0.114±0.026 | +0.076±0.015 | none (cond better everywhere) |
| coop | 0.5 | +0.165±0.012 | +0.125±0.012 | none (cond better everywhere) |
| coop | 0.7 | +0.240±0.006 | +0.147±0.006 | none (cond better everywhere) |
| coop | 0.9 | +0.321±0.004 | +0.171±0.001 | none (cond better everywhere) |
| coop | 1 | +0.365±0.000 | +0.188±0.000 | none (cond better everywhere) |
| mixed | 0.3 | +0.132±0.017 | +0.156±0.022 | none (cond better everywhere) |
| mixed | 0.5 | +0.152±0.033 | +0.143±0.011 | none (cond better everywhere) |
| mixed | 0.7 | +0.232±0.029 | +0.147±0.003 | none (cond better everywhere) |
| mixed | 0.9 | +0.316±0.010 | +0.167±0.009 | none (cond better everywhere) |
| mixed | 1 | +0.363±0.001 | +0.187±0.000 | none (cond better everywhere) |
| uniform | 0.3 | +0.153±0.025 | +0.184±0.004 | none (cond better everywhere) |
| uniform | 0.5 | +0.189±0.012 | +0.169±0.010 | none (cond better everywhere) |
| uniform | 0.7 | +0.249±0.007 | +0.157±0.005 | none (cond better everywhere) |
| uniform | 0.9 | +0.317±0.007 | +0.170±0.002 | none (cond better everywhere) |
| uniform | 1 | +0.352±0.015 | +0.184±0.004 | none (cond better everywhere) |

**`q06raw` — cautious partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | +0.039±0.028 | +0.065±0.027 | none (cond better everywhere) |
| comp | 0.5 | +0.094±0.026 | +0.090±0.024 | none (cond better everywhere) |
| comp | 0.7 | +0.112±0.025 | +0.079±0.012 | none (cond better everywhere) |
| comp | 0.9 | +0.113±0.027 | +0.071±0.022 | none (cond better everywhere) |
| comp | 1 | +0.109±0.027 | +0.068±0.024 | none (cond better everywhere) |
| coop | 0.3 | +0.156±0.023 | +0.105±0.019 | none (cond better everywhere) |
| coop | 0.5 | +0.238±0.013 | +0.148±0.007 | none (cond better everywhere) |
| coop | 0.7 | +0.278±0.005 | +0.158±0.002 | none (cond better everywhere) |
| coop | 0.9 | +0.298±0.004 | +0.160±0.001 | none (cond better everywhere) |
| coop | 1 | +0.304±0.000 | +0.158±0.000 | none (cond better everywhere) |
| mixed | 0.3 | +0.042±0.053 | +0.052±0.038 | none (cond better everywhere) |
| mixed | 0.5 | +0.156±0.087 | +0.116±0.047 | none (cond better everywhere) |
| mixed | 0.7 | +0.255±0.050 | +0.147±0.015 | none (cond better everywhere) |
| mixed | 0.9 | +0.290±0.011 | +0.154±0.010 | none (cond better everywhere) |
| mixed | 1 | +0.302±0.002 | +0.157±0.001 | none (cond better everywhere) |
| uniform | 0.3 | +0.101±0.018 | +0.108±0.014 | none (cond better everywhere) |
| uniform | 0.5 | +0.215±0.008 | +0.157±0.008 | none (cond better everywhere) |
| uniform | 0.7 | +0.272±0.009 | +0.157±0.003 | none (cond better everywhere) |
| uniform | 0.9 | +0.292±0.007 | +0.157±0.003 | none (cond better everywhere) |
| uniform | 1 | +0.292±0.015 | +0.154±0.005 | none (cond better everywhere) |

**`q06raw` — unreliable partner — reward**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | +0.103±0.008 | +0.125±0.009 | none (cond better everywhere) |
| comp | 0.5 | +0.091±0.009 | +0.114±0.009 | none (cond better everywhere) |
| comp | 0.7 | +0.093±0.020 | +0.131±0.009 | none (cond better everywhere) |
| comp | 0.9 | +0.111±0.033 | +0.161±0.017 | none (cond better everywhere) |
| comp | 1 | +0.120±0.040 | +0.182±0.016 | none (cond better everywhere) |
| coop | 0.3 | +0.114±0.026 | +0.061±0.023 | none (cond better everywhere) |
| coop | 0.5 | +0.165±0.012 | +0.034±0.013 | none (cond better everywhere) |
| coop | 0.7 | +0.240±0.006 | +0.023±0.007 | none (cond better everywhere) |
| coop | 0.9 | +0.321±0.004 | +0.010±0.002 | none (cond better everywhere) |
| coop | 1 | +0.365±0.000 | +0.000±0.000 | none (cond better everywhere) |
| mixed | 0.3 | +0.132±0.017 | +0.103±0.009 | none (cond better everywhere) |
| mixed | 0.5 | +0.152±0.033 | +0.065±0.021 | none (cond better everywhere) |
| mixed | 0.7 | +0.232±0.029 | +0.039±0.028 | none (cond better everywhere) |
| mixed | 0.9 | +0.316±0.010 | +0.021±0.018 | none (cond better everywhere) |
| mixed | 1 | +0.363±0.001 | +0.002±0.003 | none (cond better everywhere) |
| uniform | 0.3 | +0.153±0.025 | +0.110±0.005 | none (cond better everywhere) |
| uniform | 0.5 | +0.189±0.012 | +0.062±0.008 | none (cond better everywhere) |
| uniform | 0.7 | +0.249±0.007 | +0.034±0.010 | none (cond better everywhere) |
| uniform | 0.9 | +0.317±0.007 | +0.021±0.003 | none (cond better everywhere) |
| uniform | 1 | +0.352±0.015 | +0.021±0.016 | none (cond better everywhere) |

**`q06raw` — unreliable partner — S_C**

| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |
|---|---|---|---|---|
| comp | 0.3 | +0.039±0.028 | +0.021±0.014 | none (cond better everywhere) |
| comp | 0.5 | +0.094±0.026 | +0.068±0.020 | none (cond better everywhere) |
| comp | 0.7 | +0.112±0.025 | +0.128±0.014 | none (cond better everywhere) |
| comp | 0.9 | +0.113±0.027 | +0.148±0.014 | none (cond better everywhere) |
| comp | 1 | +0.109±0.027 | +0.152±0.009 | none (cond better everywhere) |
| coop | 0.3 | +0.156±0.023 | +0.055±0.006 | none (cond better everywhere) |
| coop | 0.5 | +0.238±0.013 | +0.049±0.007 | none (cond better everywhere) |
| coop | 0.7 | +0.278±0.005 | +0.029±0.005 | none (cond better everywhere) |
| coop | 0.9 | +0.298±0.004 | +0.013±0.002 | none (cond better everywhere) |
| coop | 1 | +0.304±0.000 | +0.004±0.000 | none (cond better everywhere) |
| mixed | 0.3 | +0.042±0.053 | +0.016±0.033 | none (cond better everywhere) |
| mixed | 0.5 | +0.156±0.087 | +0.041±0.040 | none (cond better everywhere) |
| mixed | 0.7 | +0.255±0.050 | +0.042±0.017 | none (cond better everywhere) |
| mixed | 0.9 | +0.290±0.011 | +0.025±0.016 | none (cond better everywhere) |
| mixed | 1 | +0.302±0.002 | +0.006±0.003 | none (cond better everywhere) |
| uniform | 0.3 | +0.101±0.018 | +0.033±0.002 | none (cond better everywhere) |
| uniform | 0.5 | +0.215±0.008 | +0.043±0.004 | none (cond better everywhere) |
| uniform | 0.7 | +0.272±0.009 | +0.038±0.010 | none (cond better everywhere) |
| uniform | 0.9 | +0.292±0.007 | +0.024±0.006 | none (cond better everywhere) |
| uniform | 1 | +0.292±0.015 | +0.023±0.016 | none (cond better everywhere) |

