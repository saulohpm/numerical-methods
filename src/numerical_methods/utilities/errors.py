from typing import Sequence

def error_calculate(vv: float, va: float, type: str = "rel_abs"):
    """
    Calculate the error between a reference value and an approximate value.

    Parameters
    ----------
    vv : float
        Reference (true) value.
    va : float
        Approximate value.
    type : str, default="rel_abs"
        Error type. Options are:
        - "abs" : absolute error.
        - "rel_abs" : absolute relative error.
        - "rel_frac" : signed relative error.

    Returns
    -------
    float
        Calculated error.

    Raises
    ------
    ValueError
        If `type` is not one of "abs", "rel_abs", or "rel_frac".
    """

    type = type.lower()

    if type in ("rel_abs", "rel_frac") and vv == 0:
        raise ValueError("ERROR: Relative error (vv) is undefined when the exact value is zero.")

    if type == "abs":
        error = abs(vv - va)

    elif type == "rel_abs":
        error = abs((vv - va) / vv)

    elif type == "rel_frac":
        error = (vv - va) / vv

    else:
        raise ValueError("ERROR: Enter a valid error type in the 'type' field. The options are 'abs', 'rel_abs', and 'rel_frac'.")

    return error


def objective_functions(Qsim: Sequence[float],
                        Qobs: Sequence[float],
                        type: str = "MSE"
                        ):
    """
    Calculate an objective (goodness-of-fit) function between simulated and
    observed values.

    Parameters
    ----------
    Qsim : sequence of float
        Simulated values. Must contain at least `N` elements.
    Qobs : sequence of float
        Observed (reference) values. Must contain at least `N` elements.
    type : str, default="MSE"
        Objective function (case-insensitive). Options are:
        - "MSE" : mean squared error.
        - "RMSE" : root mean squared error.
        - "MAE" : mean absolute error.
        - "MBE" : mean bias error (signed; positive when `Qsim` overestimates).
        - "NSE" : Nash-Sutcliffe efficiency.
        - "R²" : coefficient of determination.

    Returns
    -------
    float
        Value of the selected objective function.

    Raises
    ------
    ValueError
        If `type` is not one of "MSE", "RMSE", "MAE", "MBE", "NSE", or "R²".
    """

    N = len(Qobs)
    type = type.upper()

    if type == "MSE":
        MSE = 0
    
        for i in range(N):
            MSE += (Qsim[i] - Qobs[i]) ** 2

        return 1 / N * MSE

    elif type == "RMSE":
        return objective_functions(Qsim, Qobs, N, "MSE") ** (0.5)

    elif type == "MAE":
        MAE = 0

        for i in range(N):
            MAE += abs(Qsim[i] - Qobs[i])

        return 1 / N * MAE

    elif type == "NSE":
        x = y = 0
        Qobs_average = sum(Qobs) /  N

        for i in range(N):
            x += (Qsim[i] - Qobs[i]) ** 2
            y += (Qobs[i] - Qobs_average) ** 2

        if y == 0:
            raise ValueError("ERROR: NSE is undefined when all observed values are equal.")
        
        NSE = x / y

        return 1 - NSE

    elif type in ("R²", "R2"):
        R = 0
        Qsim_var = 0
        Qobs_var = 0

        Qobs_average = sum(Qobs) / N
        Qsim_average = sum(Qsim) / N

        for i in range(N):
            R += (Qsim[i] - Qsim_average) * (Qobs[i] - Qobs_average)
            Qsim_var += (Qsim[i] - Qsim_average) ** 2
            Qobs_var += (Qobs[i] - Qobs_average) ** 2

        R = R / (Qsim_var * Qobs_var) ** (0.5)

        return R ** 2

    elif type == "MBE":
        MBE = 0

        for i in range(N):
            MBE += (Qsim[i] - Qobs[i])

        return 1 / N * MBE
    
    else:
        raise ValueError("ERROR: Enter a valid error type in the 'type' field.")