using Statistics, Random, Plots, Distributions, DataFrames, Base.Threads, StatsBase, FFTW, LinearAlgebra, Interpolations

# Erlenbach Attributes
mean_spacing = 1.0
std_dev = (0.3045*mean_spacing) / 2
reach_length = 105 * mean_spacing

# Generate Regular Initial Distribution
function RegularSpacing(step_count, av_space)
    return (0:(step_count-1)) .* av_space
end

# Place step in space between adjacent steps using normal distribution
function adjustment!(vector::Vector{Float64}, exclusion::Float64, reach_length::Float64; DEBUG=false)
    n = length(vector)
    i = 2
    max_retries = n
    retries = 0
    sort!(vector)
    while i < n
        n = length(vector)
        if i >= n
            break
        end

        if (vector[i] - vector[i-1]) < exclusion
            if DEBUG
                @info "Adjusting index $i."
            end

            lower = vector[i-1] + exclusion
            upper = (i + 1 <= n) ? vector[i+1] - exclusion : reach_length - exclusion

            if upper > lower # Tests if addition switches bound locations (equivalent to gap being less than 2*exclusion)
                if DEBUG
                    @info "Using space between upstream and downstream steps."
                end

                middle = (lower + upper) / 2
                stddev_local = (upper - lower) / 6
                x = middle + randn() * stddev_local # Instead of defined truncated normal, clamp from scaled normal to save time
                vector[i] = clamp(x, lower, upper) # Place step in space remaining between exlusion zones
                retries = 0
            else
                # Find next step with enough space to fit all between steps
                if DEBUG
                    @info "Downstream space insufficient. Checking farther downstream."
                end

                iteration = 1
                j = i + 1
                while j < n && (vector[j] - vector[i-1]) < (2 * exclusion * iteration)
                    iteration += 1
                    j += 1
                end

                if j == n
                    if (vector[end] - vector[i-1]) >= (2 * exclusion * (iteration - 1)) # When pinned against last step, back propagate regularization
                        if DEBUG
                            @info "Regularizing full reach."
                        end

                        vector[end] = reach_length
                        for l in n:-1:2
                            vector[l-1] = vector[l] - exclusion
                        end 
                        break
                    elseif (vector[end] - vector[i-1]) <= (2 * exclusion * (iteration - 1)) # Delete due to insufficient space and redefine
                        if DEBUG
                            @info "Last step provides insufficient space. Removing steps."
                        end

                        #==while i < length(vector) && (vector[i+1] - vector[i-1]) < (2*exclusion)
                            deleteat!(vector, i+1)
                            if DEBUG
                                @info "Removed step $(i+1)"
                            end
                        end=#
                        n = length(vector)
                        if i + 1 < n
                            lower = vector[i-1] + exclusion
                            upper = vector[i+1] - exclusion
                            if upper > lower
                                if DEBUG
                                    @info "Using available space after deletions."
                                end
                                middle = (lower + upper) / 2
                                stddev_local = (upper - lower) / 6
                                x = middle + randn() * stddev_local
                                vector[i] = clamp(x, lower, upper)
                                retries = 0
                            else
                                if DEBUG
                                    @info "Regularizing full reach after deletions."
                                end
                                vector[end] = reach_length
                                for l in n:-1:2
                                    vector[l-1] = vector[l] - exclusion
                                end 
                                break
                            end
                        else
                            if DEBUG
                                @info "Regularizing full reach after deletions."
                            end
                            vector[end] = reach_length
                            for l in n:-1:2
                                vector[l-1] = vector[l] - exclusion
                            end 
                            break
                        end
                    end
                end

                if j < n
                    if DEBUG
                        @info "Using space between step $i and step $j of $n."
                    end

                    upper = vector[j] - exclusion
                    interval = (upper - lower) / iteration
                    for k in 1:iteration
                        if ((i - 1) + k) > n
                            break
                        end
                        ghost_bound = (lower + (k * interval))
                        middle = (lower + ghost_bound) / 2
                        stddev_local = (ghost_bound - lower) / 6
                        x = middle + randn() * stddev_local
                        vector[(i - 1) + k] = clamp(x, lower, ghost_bound)
                    end
                    retries = 0
                end
            end
        end
        if (vector[i] - vector[i-1]) < exclusion
            retries += 1
            if retries > max_retries
                if DEBUG
                    @warn "Max retries exceeded at index $i; regularizing spacing."
                end
                vector[i] = vector[i-1] + exclusion
                retries = 0
                i += 1
            else
                # recheck same i on next loop iteration
                continue
            end
        else
            retries = 0
            i += 1
        end
    end

    # Check last pair
    if (vector[end] - vector[end-1]) < exclusion
        lower = vector[end-2] + exclusion
        upper = vector[end] - exclusion

        if upper > lower 
            if DEBUG
                @info "Adjusting second to last step with available space."
            end
            middle = (lower + upper) / 2
            stddev_local = (upper - lower) / 6
            x = middle + randn() * stddev_local
            vector[end-1] = clamp(x, lower, upper)
        else
            if DEBUG
                @info "Regularizing full reach after checking final pair."
            end
            vector[end] = reach_length
            for l in n:-1:2
                vector[l-1] = vector[l] - exclusion
            end 
        end
    end

    min_spacing = minimum(diff(vector))
    if min_spacing < exclusion - 1e-8
        if DEBUG
            @info "Adjusting lingering spacing problem."
        end
        idx = argmin(diff(vector))
        vector[idx+1:end] .+= (exclusion - (vector[idx+1] - vector[idx]))
    end

    @assert minimum(diff(vector)) >= exclusion - 1e-8
    return vector
end

# Apply Exclusion Zone to Perturbed Regular Spacing
function RegularExclusion!(reg_perturbed::Vector{Float64}, exclusion_factor, mean, reach_length::Float64)
    exclusion = exclusion_factor * mean

    adjustment!(reg_perturbed, exclusion, reach_length)
    
    @assert (maximum(reg_perturbed) - minimum(reg_perturbed)) <= reach_length + 1e-4
    @assert minimum(diff(reg_perturbed)) >= exclusion - 1e-4
    return reg_perturbed
end

function MonteCarloRegular(step_count::Int, simulations::Int, exclusion_vec::AbstractVector{<:Real},
                    mean::Real, std_dev::Real; return_spacings=false)

    results = DataFrame(Statistic = ["mean", "std"])
    all_step_dists = return_spacings ? Dict{Float64, Vector{Float64}}() : nothing

    # Precompute regular spacing and Normal distribution
    regular = collect(RegularSpacing(step_count, mean))
    NormalDist = Normal(0, std_dev)

    for exc in exclusion_vec
        coeffs = zeros(simulations)
        dists_for_exc = return_spacings ? Vector{Vector{Float64}}(undef, simulations) : nothing

        # Pre-generate perturbations
        perturbations = rand(NormalDist, step_count, simulations)

        Threads.@threads for k in 1:simulations
            local_reg = similar(regular)
            local_reg .= regular + perturbations[:, k]

            sort!(local_reg)
            try
                RegularExclusion!(local_reg, exc, mean, reach_length)

                local_spacings = diff(local_reg)
                coeffs[k] = Statistics.std(local_spacings) / Statistics.mean(local_spacings)

                if return_spacings
                    dists_for_exc[k] = copy(local_spacings)
                end
            catch e
                print(e)
                return local_reg
                coeffs[k] = NaN  # Mark failed iteration
                if return_spacings
                    dists_for_exc[k] = Float64[]  # empty spacing
                end
            end
        end
        
        valid_coeffs = coeffs[.!isnan.(coeffs)]
        results[!, Symbol("exc_$(exc)")] = [Statistics.mean(valid_coeffs), Statistics.std(valid_coeffs)]
        if return_spacings
            all_step_dists[exc] = vcat(dists_for_exc...)
        end
    end

    return return_spacings ? (results, all_step_dists) : results
end

# Plot Regular Perturbed
function PlotInfo(results::DataFrame)
    means = results[results.Statistic .== "mean", 2:end] |> Matrix |> vec
    stds  = results[results.Statistic .== "std",  2:end] |> Matrix |> vec
    return means, stds
end

# Generate random sequence from Exponential distribution
function RandomSpacing(step_count, scale, reach_length; exclusion::Union{Real, Nothing}=nothing)
    if !isnothing(exclusion)
        ExpDist = truncated(Exponential(scale), exclusion, reach_length)
        spacings = rand(ExpDist, step_count-1)
        locations = cumsum(vcat(0.0,spacings))
    else
        ExpDist = Exponential(scale)
        spacings = rand(ExpDist, (step_count - 1))
        locations = cumsum(vcat(0.0,spacings))
    end
    return locations
end

# Enforce Maximum Reach length
function LimitReach!(locations::Vector{Float64}, reach_length::Float64)
    while maximum(locations) > reach_length
        pop!(locations)
    end
    return locations
end

function MonteCarloRandom(step_count::Int, simulations::Int, exclusion_vec::AbstractVector{<:Real}, mean::Real; return_spacings::Bool=false)

    results = DataFrame(Statistic = ["mean", "std"])
    all_step_dists = return_spacings ? Dict{Float64, Vector{Float64}}() : nothing

    for exc in exclusion_vec
        coeffs = zeros(simulations)
        dists_for_exc = return_spacings ? Vector{Vector{Float64}}(undef, simulations) : nothing

        Threads.@threads for k in 1:simulations
            try
                exclusion = exc * mean
                locations = RandomSpacing(step_count,mean,reach_length,exclusion=exclusion)
                LimitReach!(locations, reach_length)
                local_spacings = diff(locations)
                coeffs[k] = Statistics.std(local_spacings) / Statistics.mean(local_spacings)

                if return_spacings
                    dists_for_exc[k] = copy(local_spacings)
                end
            catch e
                #@warn "MonteCarlo iteration failed" exc=exc sim=k err=(e, catch_backtrace())
                coeffs[k] = NaN
                if return_spacings
                    dists_for_exc[k] = Float64[]
                end
            end
        end

        valid_coeffs = coeffs[.!isnan.(coeffs)]
        results[!, Symbol("exc_$(exc)")] = [Statistics.mean(valid_coeffs), Statistics.std(valid_coeffs)]

        if return_spacings
            all_step_dists[exc] = vcat(dists_for_exc...)  # flatten across sims
        end
    end

    return return_spacings ? (results, all_step_dists) : results
end

function MonteCarlo(step_count::Int, simulations::Int, mean::Real; return_spacings::Bool=false)

    results = DataFrame(Statistic = ["mean", "std"])
    all_step_dists = return_spacings ? Dict{Float64, Vector{Float64}}() : nothing

    coeffs = zeros(simulations)
    dists_for_exc = return_spacings ? Vector{Vector{Float64}}(undef, simulations) : nothing

    Threads.@threads for k in 1:simulations
        try
            locations = RandomSpacing(step_count, mean, reach_length)
            local_spacings = diff(locations)
            coeffs[k] = Statistics.std(local_spacings) / Statistics.mean(local_spacings)

            if return_spacings
                dists_for_exc[k] = copy(local_spacings)
            end
        catch e
            coeffs[k] = NaN
            if return_spacings
                dists_for_exc[k] = Float64[]
            end
        end
    end

    valid_coeffs = coeffs[.!isnan.(coeffs)]
    results[!, Symbol("exc_0")] = [Statistics.mean(valid_coeffs), Statistics.std(valid_coeffs)]

    if return_spacings
        all_step_dists[1] = vcat(dists_for_exc...)  # flatten across sims
    end

    return return_spacings ? (results, all_step_dists) : results
end

function simulate_tpp(R, δ; Nmax=100, Destruction::Bool=false)
    positions = Float64[]
    free_intervals = Vector{Tuple{Float64, Float64}}(undef, 0)

    if R <= 2*δ
        error("No space for even one element — increase R or reduce δ.")
    end
    
    iter = 0
    while true
        iter += 1
        if δ == 0
            # No exclusion: pure uniform process, stop after Nmax points
            push!(positions, rand() * R)
            if iter >= Nmax
                break
            else
                continue
            end
        end

        # --- normal δ > 0 case ---
        n = length(positions)
        empty!(free_intervals)
        if n == 0
            push!(free_intervals, (0.0, R))
        else
            prev = 0.0
            @inbounds for x in positions
                left = max(prev, x - δ)
                right = min(R, x + δ)
                if left > prev
                    push!(free_intervals, (prev, left))
                end
                prev = right
            end
            if prev < R
                push!(free_intervals, (prev, R))
            end
        end

        if isempty(free_intervals)
            break
        end

        @inbounds begin
            lengths = [b - a for (a,b) in free_intervals]
            totalL = sum(lengths)
            if totalL <= 0
                break
            end
            probs = lengths ./ totalL
            idx = sample(1:length(free_intervals), Weights(probs))
            a, b = free_intervals[idx]
            xnew = a + rand() * (b - a)
            insert!(positions, searchsortedfirst(positions, xnew), xnew)

            if Destruction
                if iter >= 500
                    break
                end
                # Removal Probability
                removal_prob = 1 - exp(log(0.75) * (length(positions) / Nmax))
                if rand() < removal_prob && length(positions) > 1
                    # Remove random existing point that was not just added
                    remove_idx = rand(1:length(positions))
                    while positions[remove_idx] == xnew
                        remove_idx = rand(1:length(positions))
                    end
                    deleteat!(positions, remove_idx)
                end 
            end
        end
    end

    return positions
end

function MonteCarloTPP(simulations::Int, exclusion_vec::AbstractVector{<:Real}; return_spacings::Bool=false, Destruction::Bool=false)

    results = DataFrame(Statistic = ["mean", "std"])
    all_step_dists = return_spacings ? Dict{Float64, Vector{Float64}}() : nothing

    for exc in exclusion_vec
        coeffs = zeros(simulations)
        dists_for_exc = return_spacings ? Vector{Vector{Float64}}(undef, simulations) : nothing

        Threads.@threads for k in 1:simulations
            try
                locations = simulate_tpp(10.0, exc, Destruction=Destruction)
                local_spacings = diff(locations)
                coeffs[k] = Statistics.std(local_spacings) / Statistics.mean(local_spacings)

                if return_spacings
                    dists_for_exc[k] = copy(local_spacings)
                end
            catch e
                #@warn "MonteCarlo iteration failed" exc=exc sim=k err=(e, catch_backtrace())
                coeffs[k] = NaN
                if return_spacings
                    dists_for_exc[k] = Float64[]
                end
            end
        end

        valid_coeffs = coeffs[.!isnan.(coeffs)]
        results[!, Symbol("exc_$(exc)")] = [Statistics.mean(valid_coeffs), Statistics.std(valid_coeffs)]

        if return_spacings
            all_step_dists[exc] = vcat(dists_for_exc...)  # flatten across sims
        end
    end

    return return_spacings ? (results, all_step_dists) : results
end