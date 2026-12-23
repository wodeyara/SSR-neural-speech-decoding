"""
Causal phase and amplitude estimates of several oscillations from a state-space oscillator model.

Every oscillator is a damped, noise-driven rotation in the plane; the measured signal is the sum of the real parts of
all oscillators plus white observation noise. A Kalman filter tracks the oscillators sample by sample, using past data
only. The model parameters are either fixed (as in the decoding pipeline, where SOMATA provides them) or estimated with
expectation maximisation (EM) on the first window of data.

The primary benefit over bandpass filtering is that the oscillators are estimated jointly, without assuming that a
rhythm stays in the middle of a fixed frequency band.
"""

import time as _time  # under another name: `time` is also an argument of causalPhaseEM_MKmdl_noSeg

import numpy as np

_eps = np.finfo(float).eps


def causalPhaseEM_MKmdl_noSeg(y, initParams, flagNoFit, time=False, warmup_blocks=40):
    """
    Causal estimates of all oscillators of one channel.

    Parameters
    ----------
    y : array (samples,)
        Measured signal, at least two windows long.
    initParams : dict
        freqs : centre frequency of every oscillator (Hz)
        Fs : sampling rate (Hz)
        ampVec : damping factor of every oscillator (0.99 is a good initial value for EM)
        sigmaFreqs : state-noise variance of every oscillator (0.1 is a good initial value for EM)
        sigmaObs : observation-noise variance
        windowSize : samples used to fit the parameters; the states are zero during this window
    flagNoFit : bool
        True: use the parameters in initParams as they are. False: refine them with EM on the first window.
    time : bool
        If True, time every 50 ms block of Kalman updates and return the statistics in
        returnParams['_timing_50ms'] (the first `warmup_blocks` blocks are discarded).
    warmup_blocks : int
        See `time`.

    Returns
    -------
    phase : array (samples, oscillators)
        Phase of every oscillator (radians).
    allX_full : array (samples, oscillators, 2)
        Real and imaginary part of the state of every oscillator.
    returnParams : dict
        Parameters estimated by EM, in the format of initParams (empty with flagNoFit=True).
    """
    freqs = np.array(initParams['freqs'])
    Fs = initParams['Fs']
    ampVec = np.array(initParams['ampVec'])
    sigmaFreqs = np.array(initParams['sigmaFreqs'])
    sigmaObs = initParams['sigmaObs']
    windowSize = initParams['windowSize']

    if len(freqs) != len(ampVec):
        raise ValueError(f'freqs ({len(freqs)}) and ampVec ({len(ampVec)}) must have the same length')
    if windowSize < Fs:
        print('The window must be at least one second long. Setting it equal to the sampling rate.')
        windowSize = Fs
    if len(y) < 2 * windowSize:
        raise ValueError(f'signal of {len(y)} samples is too short; at least {2 * windowSize} (two windows) are needed')

    n_osc = len(freqs)
    if flagNoFit:
        omega, ampEst, allQ, R = freqs, ampVec, sigmaFreqs, np.array([[sigmaObs]])
        returnParams = {}
        x = np.zeros(2 * n_osc)
        P = np.eye(2 * n_osc) * 0.001
    else:
        omega, ampEst, allQ, R, stateVec, stateCov = fit_MKModel_multSines(
            y[:windowSize], freqs, Fs, ampVec, sigmaFreqs, sigmaObs
        )
        returnParams = {'freqs': omega, 'ampVec': ampEst, 'sigmaFreqs': allQ, 'sigmaObs': R}
        x = stateVec[:, -1]
        P = stateCov[:, :, -1]

    phi, Q, M = genParametersSoulatMdl_sspp(omega, Fs, ampEst, allQ)
    allX = np.zeros((2 * n_osc, len(y)))
    samples_in_50ms = round(0.050 * Fs)
    block_times_ms = []
    block_start = None
    for tp in range(windowSize, len(y)):
        if time and (tp - windowSize) % samples_in_50ms == 0:
            block_start = _time.perf_counter()

        x, P = oneStepKFupdate_sspp(x, y[tp], phi, M, Q, R, P)
        allX[:, tp] = x

        if time and (tp - windowSize + 1) % samples_in_50ms == 0:
            block_times_ms.append((_time.perf_counter() - block_start) * 1000)

    if time:
        valid_times = np.asarray(block_times_ms[warmup_blocks:])
        returnParams['_timing_50ms'] = {
            'mean_ms': np.mean(valid_times),
            'median_ms': np.median(valid_times),
            'p95_ms': np.percentile(valid_times, 95),
            'max_ms': np.max(valid_times),
            'std_ms': np.std(valid_times),
            'n_blocks': len(valid_times),
            'all_times_ms': valid_times,
        }

    allX_full = allX.reshape(n_osc, 2, -1).transpose(2, 0, 1)
    phase = np.angle(allX_full[:, :, 0] + 1j * allX_full[:, :, 1])
    return phase, allX_full, returnParams


def genParametersSoulatMdl_sspp(freqs, Fs, ampVector, sigmaFreqs):
    """
    Matrices of the oscillator model of Soulat et al.: transition phi, state noise Q and observation M (column vector).
    """
    n = len(freqs)
    rotMat = np.zeros((n, 2, 2))
    varMat = np.zeros((n, 2, 2))
    for i, freq in enumerate(freqs):
        rotMat[i, :, :] = createRotMat(freq, Fs) * ampVector[i]
        varMat[i, :, :] = np.diag([sigmaFreqs[i], sigmaFreqs[i]])

    phi = stackBlockMat(rotMat)
    Q = stackBlockMat(varMat)
    M = np.zeros((n * 2, 1))
    M[::2, 0] = 1.0  # the signal contains the real part of every oscillator
    return phi, Q, M


def createRotMat(freq, Fs):
    """Rotation by the phase advance of an oscillation at `freq` during one sample."""
    c = np.cos(2 * np.pi * freq / Fs)
    s = np.sin(2 * np.pi * freq / Fs)
    return np.array([[c, -s], [s, c]])


def stackBlockMat(allMat):
    """Block-diagonal matrix of the square matrices allMat (blocks, size, size)."""
    n_blocks, block_size = allMat.shape[:2]
    fullMat = np.zeros((n_blocks * block_size, n_blocks * block_size))
    for i in range(n_blocks):
        start = i * block_size
        fullMat[start : start + block_size, start : start + block_size] = allMat[i, :, :]
    return fullMat


def oneStepKFupdate_sspp(x, y, phi, M, Q, R, P):
    """
    One prediction and update step of the Kalman filter.

    Parameters
    ----------
    x, P : state (states,) or (states, 1) and its covariance after the previous sample
    y : new sample
    phi, M, Q, R : model matrices, see genParametersSoulatMdl_sspp, and observation-noise variance

    Returns
    -------
    x_new, P_new : filtered state (states,) and covariance
    """
    n_states = len(x)
    x = x.reshape((n_states, 1))
    M = M.reshape((n_states, 1))

    # Prediction
    x_pred = phi @ x
    P_pred = phi @ P @ phi.T + Q

    # Kalman gain
    K = (P_pred @ M) / (M.T @ P_pred @ M + R).item()

    # Update
    innovation = (y - (M.T @ x_pred)).item()
    x_new = x_pred + K * innovation
    P_new = (np.eye(n_states) - K @ M.T) @ P_pred
    P_new = 0.5 * (P_new + P_new.T)
    return x_new.flatten(), P_new


def fixedIntervalSmoother_sspp(x_t, x_next, P_t, P_next, phi, Q):
    """
    One backward step of the Rauch-Tung-Striebel smoother.

    Combines the filtered state x_t (column vector) and covariance P_t with the smoothed x_next and P_next of the
    following sample. Returns the smoothed state and covariance of sample t and the smoothing gain J.
    """
    P_pred = phi @ P_t @ phi.T + Q
    J = P_t @ phi.T @ np.linalg.pinv(P_pred)  # pseudo-inverse: protects against a singular prediction covariance
    x_backone = x_t + J @ (x_next - (phi @ x_t))
    P_backone = P_t + J @ (P_next - P_pred) @ J.T
    return x_backone, P_backone, J


def fit_MKModel_multSines(data, freqs, Fs, ampVec, sigmaFreqs, sigmaObs, max_iter=400, tol=1e-3):
    """
    Fit the parameters of the oscillator model with EM (Shumway and Stoffer).

    Iterates until the summed absolute change of the frequencies is at most `tol` Hz, or for `max_iter` iterations.

    Returns
    -------
    omega, ampEst, allQ : arrays (oscillators,)
        Frequencies (Hz), damping factors and state-noise variances.
    R : float
        Observation-noise variance.
    stateVec : array (states, samples)
    stateCov : array (states, states, samples)
        Smoothed states and covariances.
    """
    y = np.asarray(data).ravel()
    if sigmaFreqs is None or len(sigmaFreqs) == 0:
        sigmaFreqs = 0.1 * np.ones(len(freqs))
    sigmaFreqs = np.asarray(sigmaFreqs).ravel()
    if sigmaObs is None:
        sigmaObs = 10.0

    freqEst = np.asarray(freqs).ravel() / Fs
    phi, Q, M = genParametersSoulatMdl_sspp(freqs, Fs, ampVec, sigmaFreqs)
    R = float(sigmaObs)

    n_states = 2 * len(freqs)
    N = len(y)
    iter_idx = 0
    prev_error = np.inf
    while iter_idx < max_iter and prev_error > tol:
        # --- E step: forward Kalman filter ---
        xstart = np.zeros((n_states, 1))
        Pstart = 0.001 * np.eye(n_states)
        x, P = xstart, Pstart
        allX = np.zeros((n_states, N))
        allP = np.zeros((n_states, n_states, N))
        for i in range(N):
            x, P = oneStepKFupdate_sspp(x, y[i], phi, M, Q, R, P)
            allX[:, i] = x
            allP[:, :, i] = P

        # --- E step: backward fixed-interval smoother ---
        newAllX = np.zeros_like(allX)
        newAllP = np.zeros_like(allP)
        allJ = np.zeros((n_states, n_states, N))
        x_n = allX[:, -1].reshape((n_states, 1))
        P_n = allP[:, :, -1]
        newAllX[:, -1] = x_n.ravel()
        newAllP[:, :, -1] = P_n
        for i in range(N - 2, -1, -1):
            x_n, P_n, J = fixedIntervalSmoother_sspp(allX[:, i].reshape((n_states, 1)), x_n, allP[:, :, i], P_n, phi, Q)
            newAllX[:, i] = x_n.ravel()
            newAllP[:, :, i] = P_n
            allJ[:, :, i] = J

        # --- E step: covariance of the states of consecutive samples ---
        allP_N_N1 = np.zeros((n_states, n_states, N))
        if N >= 2:
            P_tmp = phi @ allP[:, :, -2] @ phi.T + Q
            K_tmp = P_tmp @ M / ((M.T @ P_tmp @ M).item() + R)
            allP_N_N1[:, :, -1] = (np.eye(n_states) - K_tmp @ M.T) @ phi @ allP[:, :, -2]
            for i in range(N - 2, 0, -1):
                term = allP_N_N1[:, :, i + 1] - phi @ allP[:, :, i]
                allP_N_N1[:, :, i] = allP[:, :, i] @ allJ[:, :, i - 1].T + allJ[:, :, i] @ term @ allJ[:, :, i - 1].T
        allP_N_N1[:, :, 0] = np.eye(n_states)

        # --- M step: sufficient statistics and observation noise ---
        A = Pstart + xstart @ xstart.T
        B = np.zeros((n_states, n_states))
        C = np.zeros((n_states, n_states))
        R_num = 0.0
        for i in range(N):
            if i > 0:
                A = A + newAllP[:, :, i - 1] + np.outer(newAllX[:, i - 1], newAllX[:, i - 1])
                B = B + allP_N_N1[:, :, i] + np.outer(newAllX[:, i], newAllX[:, i - 1])
            C = C + newAllP[:, :, i] + np.outer(newAllX[:, i], newAllX[:, i])
            y_minus = y[i] - (M.T @ newAllX[:, i].reshape((n_states, 1))).item()
            R_num = R_num + (M.T @ newAllP[:, :, i] @ M).item() + (y_minus * y_minus)
        R = (1.0 / N) * R_num

        # --- M step: frequency, damping and state noise of every oscillator from its 2 x 2 blocks ---
        oldFreq = freqEst * Fs / (2.0 * np.pi)
        freqEst = np.zeros(len(freqs))
        ampEst = np.zeros(len(freqs))
        allQ = np.zeros(len(freqs))
        for idx in range(len(freqs)):
            block = slice(2 * idx, 2 * idx + 2)
            A_tmp, B_tmp, C_tmp = A[block, block], B[block, block], C[block, block]
            numerator = B_tmp[1, 0] - B_tmp[0, 1]
            denom = np.trace(B_tmp)
            freqEst[idx] = 0.0 if np.abs(denom) < _eps else np.arctan2(numerator, denom)
            denomA = np.trace(A_tmp)
            amp_val = 0.0 if denomA < _eps else np.sqrt(numerator**2 + (np.trace(B_tmp)) ** 2) / denomA
            ampEst[idx] = min(amp_val, 1.0 - _eps)  # keep the oscillator stable
            allQ[idx] = (1.0 / (2.0 * N)) * (np.trace(C_tmp) - (ampEst[idx] ** 2) * np.trace(A_tmp))

        omega = freqEst * Fs / (2.0 * np.pi)
        phi, Q, M = genParametersSoulatMdl_sspp(omega, Fs, ampEst, allQ)
        iter_idx += 1
        prev_error = np.sum(np.abs(omega - oldFreq))

    return omega, ampEst, allQ, float(R), newAllX, newAllP


def demo_mu_rhythm_phase_estimation():
    """Track a noisy 11 Hz mu rhythm with a 22 Hz harmonic (synthetic data), including the EM fit, and plot it."""
    import matplotlib.pyplot as plt

    Fs = 1000
    t = np.arange(0, 3, 1 / Fs)
    mu_freq = 11
    data = (
        0.8 * np.sin(2 * np.pi * mu_freq * t)
        + 0.2 * np.sin(2 * np.pi * 2 * mu_freq * t)
        + 0.5 * np.random.randn(len(t))
    )

    # Remove slow drift with a moving average; the signal is padded with its mean at both ends
    kernel_size = 1000
    padding = np.full(kernel_size, np.mean(data))
    padded = np.concatenate((padding, data, padding))
    drift = np.convolve(padded, np.ones(kernel_size) / kernel_size, mode='same')
    data = data - drift[kernel_size : kernel_size + len(data)]

    initParams = {
        'freqs': [2, 11, 22],
        'Fs': Fs,
        'ampVec': [0.99, 0.99, 0.99],
        'sigmaFreqs': [0.01, 0.01, 0.01],
        'sigmaObs': 1.0,
        'windowSize': 1000,
    }
    phase, allX_full, returnParams = causalPhaseEM_MKmdl_noSeg(data, initParams, flagNoFit=False)
    print('Estimated parameters:')
    for k, v in returnParams.items():
        print(f'  {k}: {v}')

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(phase[:, 1])
    axes[0].set_title('Estimated phase of the 11 Hz oscillator')
    axes[0].set_ylabel('Phase (radians)')
    axes[1].plot(data, color='gray')
    axes[1].set_title('Simulated EEG (mu rhythm)')
    axes[1].set_xlabel('Time (samples)')
    axes[1].set_ylabel('Amplitude')
    fig.tight_layout()
    plt.show()
    return phase, allX_full, returnParams


if __name__ == '__main__':
    demo_mu_rhythm_phase_estimation()
