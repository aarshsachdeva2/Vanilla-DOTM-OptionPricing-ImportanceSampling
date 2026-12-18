# Monte Carlo Option Pricing: VMC and Importance Sampling

## Overview

This project contains Python scripts for downloading and preparing
options-market data, estimating option prices with Monte Carlo methods,
and comparing simulation results with analytical or lattice benchmarks.

The code includes:

-   **European call-option pricing** using standard Monte Carlo
    simulation (VMC) and importance sampling (IS).
-   **American put-option pricing** using a Longstaff--Schwartz-style
    least-squares Monte Carlo (LSM) approach.
-   **Benchmark calculations** using Black--Scholes and a
    Cox--Ross--Rubinstein (CRR) binomial tree.
-   **Uncertainty and performance comparisons**, including standard
    errors, 95% confidence intervals, and execution times.

The scripts are research/experiment code rather than a packaged
command-line application. Several scripts expect intermediate files or
modules to exist in particular relative locations.

## Repository files

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `files(2).py`                       Downloads the historical options
                                      ZIP archive, extracts the daily CSV
                                      files, combines them into one
                                      DataFrame, and saves
                                      `option_data.pkl`.

  `interest_rates(2).py`              Downloads selected Treasury
                                      constant-maturity series from FRED
                                      and saves them together as
                                      `interest_rates.pkl`.

  `data(3).py`                        Loads the options and interest-rate
                                      pickle files, filters SPXW European
                                      call observations, estimates time
                                      to maturity and interpolated
                                      risk-free rates, and calculates a
                                      30-observation rolling annualized
                                      volatility estimate. It creates
                                      `new_df` for use by the pricing
                                      code.

  `European(1).py`                    Contains the core simulation and
                                      pricing functions for European
                                      options, plus Black--Scholes and
                                      CRR benchmark functions and an LSM
                                      implementation. It also contains
                                      commented-out experiment code and
                                      an active CRR calculation at the
                                      end.

  `American(1).py`                    Contains stock-path generation,
                                      likelihood-ratio weights, and an
                                      LSM-style American put-pricing
                                      implementation. Its active
                                      experiment section runs simulations
                                      for the configured drift-shift
                                      values and prints estimates and
                                      confidence bounds.

  `American_result(1).py`             Loads saved experiment results,
                                      calculates sample means and
                                      standard errors, obtains CRR
                                      benchmark prices through `MC.CRR`,
                                      and plots price confidence
                                      intervals and execution-time
                                      comparisons.

  `European_result(1).py`             Loads saved Monte Carlo result
                                      arrays from `Monte_Carlo_Results/`
                                      and plots VMC and IS estimates, 95%
                                      confidence intervals,
                                      Black--Scholes benchmark prices,
                                      and execution times.
  -----------------------------------------------------------------------

## Workflow

The intended data-preparation sequence is:

1.  **Download options data**

    ``` bash
    python "files(2).py"
    ```

    This downloads `options_sample_2022H2.zip` if it is not already
    present, extracts its contents into `options_data/`, reads the
    matching daily options CSV files, and writes `option_data.pkl`.

2.  **Download interest-rate data**

    ``` bash
    python "interest_rates(2).py"
    ```

    This retrieves the FRED series `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`,
    and `DGS2`, then writes `interest_rates.pkl`.

3.  **Prepare the model input DataFrame**

    ``` bash
    python "data(3).py"
    ```

    The script reads `option_data.pkl` and `interest_rates.pkl` from its
    expected relative location and builds `new_df`. The European pricing
    script imports this object with `from data import new_df as df`;
    therefore, make sure the prepared module is importable as `data.py`
    (or adjust the import to match the actual filename).

4.  **Run pricing experiments** Run the relevant pricing script after
    checking its configuration and required inputs:

    ``` bash
    python "European(1).py"
    python "American(1).py"
    ```

    The scripts use hard-coded experiment parameters near their active
    experiment sections. See [Configuration](#configuration).

5.  **Generate result plots** Run a result script after the
    corresponding result files have been created:

    ``` bash
    python "European_result(1).py"
    python "American_result(1).py"
    ```

> **Important:** The filenames shown above are the uploaded filenames.
> Some scripts import modules or load files under different names (for
> example, `data`, `MC`, and `Monte_Carlo_Results`). Rename files or
> update imports and paths so that they agree before running the full
> workflow.

## Methods

### European options

`European(1).py` provides the following main functions:

-   `stock_price(...)`: generates simulated stock-price paths using a
    lognormal process.
-   `Radon_ratio(...)` and `Radon_ratio2(...)`: calculate
    likelihood-ratio weights for drift-shifted paths. In the VMC case,
    or when the shift is zero, the weights are ones.
-   `european_MC(...)`: calculates terminal call payoffs for the
    requested strike moneyness and applies the likelihood-ratio weights.
-   `discount(...)`: discounts a value at the risk-free rate.
-   `BS(...)`: calculates Black--Scholes call prices.
-   `CRR(...)`: calculates American-style put values on a binomial tree
    using early-exercise decisions.
-   `LSM(...)`: contains an LSM-style American put implementation.

The European Monte Carlo experiment code is present but is mostly
commented out in the supplied file. The active code at the bottom
currently calculates and prints CRR values; it does not automatically
run the commented European VMC/IS experiment or save its result arrays.

### American options

`American(1).py` includes:

-   `stock_price(...)`: simulates paths under a drift-shifted normal
    innovation.
-   `Likelihood_ratio(...)`: builds cumulative likelihood-ratio weights
    for the drift shift.
-   `LSM(...)`: estimates American put values by working backward
    through the simulated paths, fitting a quadratic continuation-value
    regression on in-the-money paths, and comparing continuation value
    with immediate exercise.

The active experiment configuration uses `S0 = 3896.84`, `r = 0.040473`,
`q = 0`, `sigma_yearly = 0.2283`, `T_N = 1.027397`, `t = 100`,
`sim = 10_000`, and `moneyness = [0.6]`. It runs the configured drift
shifts repeatedly and prints estimates and approximate confidence
bounds. These are example values embedded in the script, not universal
defaults.

## Configuration

Review the constants in each experiment script before running it. Common
parameters include:

  -----------------------------------------------------------------------
  Parameter                           Meaning
  ----------------------------------- -----------------------------------
  `S0`                                Initial underlying price

  `r`                                 Annualized risk-free rate

  `q` / `div`                         Dividend yield

  `sigma_yearly`                      Annualized volatility

  `T_N`                               Time to maturity in years

  `t`                                 Number of time steps

  `sim`                               Number of simulated paths

  `experiment`                        Number of experiment batches, where
                                      used

  `moneyness`                         Strike-to-spot ratio; strike is
                                      calculated as `S0 * moneyness`

  `mu`                                Drift-shift parameter used for
                                      importance sampling
  -----------------------------------------------------------------------

A moneyness value below 1 corresponds to a strike below spot; a value
above 1 corresponds to a strike above spot. The payoff direction differs
by option type: the European payoff function in `European(1).py` is a
call payoff, while the LSM routines use put intrinsic value.

## Dependencies

The code imports the following third-party Python packages:

-   NumPy
-   pandas
-   Matplotlib
-   Numba
-   SciPy

The data-download scripts use Python's standard-library modules,
including `urllib`, `zipfile`, `glob`, and `os`.

A basic environment can be prepared with:

``` bash
python -m pip install numpy pandas matplotlib numba scipy
```

Use a Python version supported by the installed Numba release.

## Input and output files

### Inputs and intermediate data

-   `options_sample_2022H2.zip` --- historical options archive
    downloaded by `files(2).py`.
-   `options_data/` --- extracted daily options CSV files.
-   `option_data.pkl` --- combined options DataFrame.
-   `interest_rates.pkl` --- downloaded FRED rate series.
-   `new_df` --- prepared DataFrame produced by `data(3).py` and
    imported by the European code.

### Experiment results

The result scripts expect saved outputs that are not generated
automatically by every active code path:

-   `Monte_Carlo_Results/VMC_price.npy`
-   `Monte_Carlo_Results/IS_price.npy`
-   `Monte_Carlo_Results/IS_SE.npy`
-   `Monte_Carlo_Results/VMC_SE.npy`
-   `Monte_Carlo_Results/BS_price.npy`
-   `Monte_Carlo_Results/end_IS.npy`
-   `Monte_Carlo_Results/end_VMC.npy`

`European_result(1).py` loads these arrays and saves a plot to
`../results/results.png`. Ensure the `Monte_Carlo_Results/` directory
and the target `../results/` directory exist in the locations expected
by the script.

`American_result(1).py` expects `results_time_numpy.pkl` and
`results_time_2_numpy.pkl`, and imports `CRR` from `MC`. Those files and
the `MC.py` module are not among the supplied files; provide them or
update the result script before running it.

## Notes and limitations

-   **Relative paths matter.** Several paths are relative to the current
    working directory or to a script's location. Run scripts from a
    consistent project directory and adjust paths if necessary.
-   **Match module names.** The uploaded data-preparation file is named
    `data(3).py`, but the European script imports `data`. Python will
    not resolve that import automatically from the uploaded filename.
-   **Check result availability.** Plotting scripts load `.npy` or
    `.pkl` result files; they do not create all the underlying
    experiment results themselves.
-   **Check the American LSM output.** In the supplied `European(1).py`,
    the active `LSM` function builds price-related arrays but does not
    return a price result. Review this implementation before relying on
    it as a callable pricing function.
-   **Validate the experiment design.** The American script appends
    results across drift-shift runs and prints summary statistics.
    Confirm that the intended samples are grouped separately by drift
    shift before interpreting those summaries.
-   **Review numerical edge cases.** Regression-based LSM requires
    enough in-the-money paths to fit the chosen polynomial. Consider
    handling cases with too few observations explicitly.
-   **Reproducibility.** The simulations use NumPy random-number
    generation without an explicit seed in the supplied active code. Set
    and record a seed if repeatable runs are required.
-   **Data source availability.** The download scripts depend on
    external endpoints (HistoricalData.net and FRED) being reachable and
    on the source data retaining the expected schema.

## Disclaimer

This repository is intended for research and educational
experimentation. Option prices and simulation outputs should be
independently validated before being used for financial, trading, or
risk-management decisions.
