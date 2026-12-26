using OrdinaryDiffEq
using DelimitedFiles
using LinearAlgebra

function main()
    if length(ARGS) < 3
        error("Usage: julia julia_pbe_check.jl <pivots_csv> <times_csv> <out_csv>")
    end
    pivots = vec(readdlm(ARGS[1], ',', Float64))
    times = vec(readdlm(ARGS[2], ',', Float64))
    out_csv = ARGS[3]

    n_bins = length(pivots)
    dx = diff(pivots)
    q = 4.0
    c_total = 50.0
    k_n = 2.0e-9
    k_plus = 0.05
    k_2 = 8.0e-8
    k_c = 0.5
    k_d = 0.01

    function pbe_rhs!(dy, y, p, t)
        m = y[1]
        o_on = y[2]
        c = @view y[4:end]

        m_pos = m > 0.0 ? m : 0.0
        mass_m = dot(pivots, c)
        mass_pos = mass_m > 0.0 ? mass_m : 0.0

        j_n = k_n * (m_pos ^ 2)
        j_2 = k_2 * mass_pos * (m_pos ^ 2)

        p_grow = 0.0
        @inbounds for i in 1:(n_bins - 1)
            p_grow += c[i]
        end

        dy[1] = -q * (j_n + j_2) + q * k_d * o_on - 2.0 * k_plus * m_pos * p_grow
        dy[2] = j_n + j_2 - (k_c + k_d) * o_on
        dy[3] = 0.0

        @inbounds for i in 1:n_bins
            dy[3 + i] = 0.0
        end
        dy[4] += k_c * o_on
        @inbounds for i in 1:(n_bins - 1)
            flux = (2.0 * k_plus * m_pos / dx[i]) * c[i]
            dy[3 + i] -= flux
            dy[4 + i] += flux
        end
        return nothing
    end

    function pbe_jac!(J, y, p, t)
        fill!(J, 0.0)
        m = y[1]
        c = @view y[4:end]
        m_pos = m > 0.0 ? m : 0.0
        mass_m = dot(pivots, c)
        mass_pos = mass_m > 0.0 ? mass_m : 0.0

        djn_dm = 2.0 * k_n * m_pos
        dj2_dm = 2.0 * k_2 * mass_pos * m_pos
        dj2_dmass = k_2 * (m_pos ^ 2)

        p_grow = 0.0
        @inbounds for i in 1:(n_bins - 1)
            p_grow += c[i]
        end

        J[1, 1] = -q * (djn_dm + dj2_dm) - 2.0 * k_plus * p_grow
        J[1, 2] = q * k_d
        @inbounds for i in 1:n_bins
            J[1, 3 + i] = -q * dj2_dmass * pivots[i]
        end
        @inbounds for i in 1:(n_bins - 1)
            J[1, 3 + i] -= 2.0 * k_plus * m_pos
        end

        J[2, 1] = djn_dm + dj2_dm
        J[2, 2] = -(k_c + k_d)
        @inbounds for i in 1:n_bins
            J[2, 3 + i] = dj2_dmass * pivots[i]
        end

        J[4, 2] = k_c
        @inbounds for i in 1:(n_bins - 1)
            dc_dm = (2.0 * k_plus / dx[i]) * c[i]
            J[3 + i, 1] -= dc_dm
            J[4 + i, 1] += dc_dm
            rate = 2.0 * k_plus * m_pos / dx[i]
            J[3 + i, 3 + i] -= rate
            J[4 + i, 3 + i] += rate
        end
        return nothing
    end

    y0 = zeros(Float64, 3 + n_bins)
    y0[1] = c_total

    f = ODEFunction(pbe_rhs!; jac=pbe_jac!)
    prob = ODEProblem(f, y0, (times[1], times[end]))
    sol = solve(prob, Rodas5P(); saveat=times, reltol=1e-9, abstol=1e-11)

    n_t = length(times)
    out = zeros(Float64, n_t, 3)
    piv_sq = pivots .^ 2
    for idx in 1:n_t
        c = @view sol.u[idx][4:end]
        out[idx, 1] = sol.t[idx]
        out[idx, 2] = dot(pivots, c)
        out[idx, 3] = dot(piv_sq, c)
    end
    writedlm(out_csv, out, ',')
end

main()
