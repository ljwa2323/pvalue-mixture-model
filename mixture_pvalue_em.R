#!/usr/bin/env Rscript
# mixture_pvalue_em.R
# Four-component p-value mixture model implementation in R

# Required libraries
require(stats)
require(methods)

#' Four-component p-value mixture model with Beta alternative components
#' 
#' This class implements a mixture model with four components:
#' 1. U(0,1) - True null, unbiased
#' 2. U(0,alpha) - True null, biased  
#' 3. Beta(a,b) - False null, unbiased
#' 4. TruncBeta(a,b; 0,alpha) - False null, biased (Beta(a,b) / F_{a,b}(alpha))
#'
#' Key improvements based on simulation insights:
#' - Robust initialization: MOM + alternative subset (MLE) fallback; optional Storey(pi0) estimation
#' - Numerical clipping: lower bounds for p and F(a,b;alpha) to avoid log(0) and underflow
#' - Constraints: a ∈ (eps, 1-eps), b ∈ (1+eps, b_max), optional enforce_order (b >= a + order_gap)
#' - Regularization: encourages a<1, b>1 shape (more stable for strong effects), prevents divergence
#'
#' @export
PValueMixture <- setRefClass(
  "PValueMixture",
  
  fields = list(
    # Model parameters
    alpha = "numeric",
    a = "numeric", 
    b = "numeric",
    
    # Training parameters
    max_iter = "numeric",
    tol = "numeric",
    grid_alpha = "numeric",
    fix_alpha = "logical",
    eps = "numeric",
    b_max = "numeric",
    n_starts = "numeric",
    
    # Stability/prior preferences
    clip_eps = "numeric",
    use_storey_pi0 = "logical",
    storey_lambda = "numeric",
    enforce_order = "logical",
    order_gap = "numeric",
    lambda_reg = "numeric",
    dirichlet_alpha = "numeric",
    
    # Fitted results
    pi_ = "numeric",
    loglik_ = "numeric",
    posteriors_ = "matrix"
  ),
  
  methods = list(
    
    initialize = function(alpha_init = 0.05,
                         a_init = 0.4,
                         b_init = 1.8,
                         max_iter = 500,
                         tol = 1e-6,
                         grid_alpha = seq(0.005, 0.25, length.out = 80),
                         fix_alpha = FALSE,
                         eps = 1e-6,
                         b_max = 15.0,
                         n_starts = 5,
                         clip_eps = 1e-12,
                         use_storey_pi0 = TRUE,
                         storey_lambda = 0.5,
                         enforce_order = FALSE,
                         order_gap = 0.0,
                         lambda_reg = 1e-4,
                         dirichlet_alpha = 1.2) {
      "Initialize the PValueMixture model"
      
      alpha <<- as.numeric(alpha_init)
      a <<- as.numeric(a_init)
      b <<- as.numeric(b_init)
      max_iter <<- as.integer(max_iter)
      tol <<- as.numeric(tol)
      grid_alpha <<- as.numeric(grid_alpha)
      fix_alpha <<- as.logical(fix_alpha)
      eps <<- as.numeric(eps)
      b_max <<- as.numeric(b_max)
      n_starts <<- as.integer(n_starts)
      
      clip_eps <<- as.numeric(clip_eps)
      use_storey_pi0 <<- as.logical(use_storey_pi0)
      storey_lambda <<- as.numeric(storey_lambda)
      enforce_order <<- as.logical(enforce_order)
      order_gap <<- as.numeric(order_gap)
      lambda_reg <<- as.numeric(lambda_reg)
      dirichlet_alpha <<- as.numeric(dirichlet_alpha)
    },
    
    .log_densities = function(p, a_param, b_param, alpha_param) {
      "Compute log densities for all four mixture components"
      
      # Prevent extreme 0/1 values
      pe <- pmax(pmin(p, 1.0 - clip_eps), clip_eps)
      n <- length(pe)
      
      # Initialize log density matrix [n, 4]
      logf <- matrix(-Inf, nrow = n, ncol = 4)
      
      # 1) U(0,1) - uniform on (0,1)
      logf[, 1] <- 0.0
      
      # 2) U(0, alpha) - uniform on (0, alpha)
      mask2 <- pe <= alpha_param
      if (any(mask2)) {
        logf[mask2, 2] <- -log(max(alpha_param, clip_eps))
      }
      
      # 3) Beta(a,b)
      log_beta_ab <- lbeta(a_param, b_param)
      logf[, 3] <- (a_param - 1.0) * log(pe) + (b_param - 1.0) * log(1 - pe) - log_beta_ab
      
      # 4) TruncBeta(a,b; 0,alpha)
      F_ab_alpha <- pbeta(alpha_param, a_param, b_param)
      F_ab_alpha <- max(F_ab_alpha, 1e-300)  # Lower bound to avoid log(0)
      log_norm <- log(F_ab_alpha)
      
      mask4 <- pe <= alpha_param
      if (any(mask4)) {
        logf[mask4, 4] <- ((a_param - 1.0) * log(pe[mask4]) +
                          (b_param - 1.0) * log(1 - pe[mask4]) -
                          log_beta_ab - log_norm)
      }
      
      return(logf)
    },
    
    .loglik = function(p, pi_param, a_param, b_param, alpha_param) {
      "Compute observed log likelihood with regularization"
      
      logf <- .self$.log_densities(p, a_param, b_param, alpha_param)
      
      # Add small constant to prevent log(0)
      log_mix <- log(pi_param + 1e-300) + t(logf)  # broadcast
      log_mix <- t(log_mix)  # back to [n, 4]
      
      # Compute logsumexp manually for each row
      ll <- sum(apply(log_mix, 1, function(x) {
        max_x <- max(x)
        max_x + log(sum(exp(x - max_x)))
      }))
      
      # Regularization term: encourage a<1, b>1
      if (lambda_reg > 0) {
        reg <- lambda_reg * (max(0.0, a_param - 1.0)^2 + max(0.0, 1.0 - b_param)^2)
        ll <- ll - reg
      }
      
      return(ll)
    },
    
    .posteriors = function(p, pi_param, a_param, b_param, alpha_param) {
      "E-step: compute posterior probabilities"
      
      logf <- .self$.log_densities(p, a_param, b_param, alpha_param)
      log_w <- log(pi_param + 1e-300) + t(logf)
      log_w <- t(log_w)  # [n, 4]
      
      # Normalize using logsumexp for numerical stability
      for (i in 1:nrow(log_w)) {
        max_val <- max(log_w[i, ])
        log_w[i, ] <- log_w[i, ] - max_val - log(sum(exp(log_w[i, ] - max_val)))
      }
      
      return(exp(log_w))
    },
    
    .mstep_pi = function(w) {
      "M-step: update mixing proportions with Dirichlet prior"
      
      # Dirichlet prior prevents component collapse
      # π_j = (sum_i w_ij + α_j - 1) / (n + sum_k (α_k - 1))
      n_samples <- nrow(w)
      alpha_prior <- rep(dirichlet_alpha, 4)
      numerator <- colSums(w) + alpha_prior - 1.0
      denominator <- n_samples + sum(alpha_prior) - 4.0
      pi_new <- numerator / denominator
      
      # Ensure non-negative and sum to 1
      pi_new <- pmax(pi_new, 1e-6)
      pi_new <- pi_new / sum(pi_new)
      
      return(pi_new)
    },
    
    .mstep_ab = function(p, w, a0, b0) {
      "M-step: update (a,b) parameters with box constraints"
      
      alpha_param <- alpha
      lam <- lambda_reg
      
      # Objective function for optimization
      nll_ab <- function(x) {
        a_val <- x[1]
        b_val <- x[2]
        
        # Box constraints
        if (!(eps < a_val && a_val < 1.0 - eps && 1.0 + eps <= b_val && b_val < b_max)) {
          return(1e10)
        }
        
        # Order constraint (optional)
        if (enforce_order && !(b_val >= a_val + order_gap)) {
          return(1e10)
        }
        
        logf <- .self$.log_densities(p, a_val, b_val, alpha_param)
        mask2 <- p <= alpha_param
        
        val <- 0.0
        
        # Component 2: U(0,alpha) - only for support
        if (any(mask2)) {
          w1_safe <- w[mask2, 2]
          logf1_safe <- logf[mask2, 2]
          finite_mask <- is.finite(logf1_safe)
          if (any(finite_mask)) {
            val <- val + sum(w1_safe[finite_mask] * logf1_safe[finite_mask])
          }
        }
        
        # Component 3: Beta(a,b) - support is (0,1)
        val <- val + sum(w[, 3] * logf[, 3])
        
        # Component 4: TruncBeta - only for support
        if (any(mask2)) {
          w3_safe <- w[mask2, 4]
          logf3_safe <- logf[mask2, 4]
          finite_mask <- is.finite(logf3_safe)
          if (any(finite_mask)) {
            val <- val + sum(w3_safe[finite_mask] * logf3_safe[finite_mask])
          }
        }
        
        # Regularization (same as in loglik)
        if (lam > 0) {
          reg <- lam * (max(0.0, a_val - 1.0)^2 + max(0.0, 1.0 - b_val)^2)
          val <- val - reg
        }
        
        return(-val)  # Minimize negative log likelihood
      }
      
      # Optimization with box constraints
      lower <- c(eps + 1e-12, 1.0 + eps + 1e-12)
      upper <- c(1.0 - eps - 1e-12, b_max - 1e-12)
      
      tryCatch({
        result <- optim(c(a0, b0), nll_ab, method = "L-BFGS-B",
                       lower = lower, upper = upper,
                       control = list(maxit = 300, factr = 1e9))
        
        if (result$convergence == 0) {
          a_hat <- result$par[1]
          b_hat <- result$par[2]
        } else {
          # Fallback on optimization failure
          a_hat <- pmax(pmin(a0, 1.0 - eps - 1e-12), eps + 1e-12)
          b_hat <- pmax(pmin(b0, b_max - 1e-12), 1.0 + eps + 1e-12)
        }
      }, error = function(e) {
        # Fallback on error
        a_hat <<- pmax(pmin(a0, 1.0 - eps - 1e-12), eps + 1e-12)
        b_hat <<- pmax(pmin(b0, b_max - 1e-12), 1.0 + eps + 1e-12)
      })
      
      # Final projection to ensure constraints
      a_hat <- pmax(pmin(a_hat, 1.0 - eps - 1e-12), eps + 1e-12)
      b_hat <- pmax(pmin(b_hat, b_max - 1e-12), 1.0 + eps + 1e-12)
      
      if (enforce_order && b_hat < a_hat + order_gap) {
        b_hat <- min(b_max - 1e-12, a_hat + order_gap + 1e-3)
      }
      
      return(c(a_hat, b_hat))
    },
    
    .mstep_alpha = function(p, w, a_param, b_param) {
      "M-step: update alpha parameter via grid search"
      
      if (fix_alpha) {
        return(alpha)
      }
      
      best_ll <- -Inf
      best_alpha <- alpha
      
      # Additional adaptive candidates: quantiles of small p, empirical 0.1, current alpha
      small_p <- quantile(p, c(0.90, 0.95, 0.99))
      cand_alpha <- unique(pmax(pmin(c(grid_alpha, small_p, 0.1, alpha), 0.99), clip_eps))
      
      for (cand in cand_alpha) {
        logf <- .self$.log_densities(p, a_param, b_param, cand)
        mask2 <- p <= cand
        
        ll <- 0.0
        
        # Component 2: U(0,alpha)
        if (any(mask2)) {
          w1_safe <- w[mask2, 2]
          logf1_safe <- logf[mask2, 2]
          finite_mask <- is.finite(logf1_safe)
          if (any(finite_mask)) {
            ll <- ll + sum(w1_safe[finite_mask] * logf1_safe[finite_mask])
          }
        }
        
        # Component 3: Beta(a,b)
        ll <- ll + sum(w[, 3] * logf[, 3])
        
        # Component 4: TruncBeta
        if (any(mask2)) {
          w3_safe <- w[mask2, 4]
          logf3_safe <- logf[mask2, 4]
          finite_mask <- is.finite(logf3_safe)
          if (any(finite_mask)) {
            ll <- ll + sum(w3_safe[finite_mask] * logf3_safe[finite_mask])
          }
        }
        
        if (ll > best_ll) {
          best_ll <- ll
          best_alpha <- cand
        }
      }
      
      return(best_alpha)
    },
    
    .smart_init = function(p) {
      "Smart initialization using MOM and optional Storey pi0 estimation"
      
      # Clip p for robust computation
      pe <- pmax(pmin(p, 1.0 - clip_eps), clip_eps)
      
      # (1) Initial mixing weights: optional Storey(pi0)
      if (use_storey_pi0) {
        lam <- storey_lambda
        pi0_hat <- min(1.0, mean(pe > lam) / (1.0 - lam + 1e-12))
        # Put "true null" (U01) to pi0_hat, distribute rest equally
        rest <- max(0.0, 1.0 - pi0_hat)
        pi_init <- c(pi0_hat, rest/3, rest/3, rest/3)
      } else {
        pi_init <- rep(0.25, 4)
      }
      
      # (2) a,b initial values:
      # Try MLE on p <= alpha subset (closer to alternative), fallback to MOM
      alpha0 <- alpha
      mask_alt <- pe <= max(alpha0, 5e-3)
      a0 <- a
      b0 <- b
      ok <- FALSE
      
      if (any(mask_alt) && sum(mask_alt) >= 30) {
        tryCatch({
          # Use method of moments for beta distribution
          p_subset <- pe[mask_alt]
          m <- mean(p_subset)
          v <- var(p_subset)
          if (v > 1e-12) {
            t <- m * (1 - m) / v - 1
            a_mle <- m * t
            b_mle <- (1 - m) * t
            if (a_mle > 0 && b_mle > 0) {
              a0 <- a_mle
              b0 <- b_mle
              ok <- TRUE
            }
          }
        }, error = function(e) {
          ok <<- FALSE
        })
      }
      
      if (!ok) {
        # MOM on all p, then clip to box constraints
        m <- mean(pe)
        v <- var(pe)
        v_eff <- max(v, 1e-12)
        t <- m * (1 - m) / v_eff - 1
        a0 <- m * t
        b0 <- (1 - m) * t
      }
      
      # Project and add small perturbation
      a0 <- pmax(pmin(a0, 1.0 - eps - 1e-6), eps + 1e-6)
      b0 <- pmax(pmin(b0, b_max - 1e-6), 1.0 + eps + 1e-6)
      
      if (enforce_order && b0 < a0 + order_gap) {
        b0 <- min(b_max - 1e-6, a0 + order_gap + 1e-3)
      }
      
      return(list(pi = pi_init, a = a0, b = b0))
    },
    
    fit = function(p) {
      "Main training function using EM algorithm with multiple starts"
      
      p <- as.numeric(p)
      
      # Require values in open interval (0,1)
      if (any(p <= 0 | p >= 1)) {
        stop("All p-values must be in the open interval (0,1)")
      }
      
      # Clip p-values at entry to avoid log(0)
      p <- pmax(pmin(p, 1.0 - clip_eps), clip_eps)
      
      best <- NULL
      set.seed(42)  # For reproducibility
      
      for (s in 1:n_starts) {
        # Initialize (multiple starts: perturb a,b)
        init <- .self$.smart_init(p)
        pi_curr <- init$pi
        a_curr <- init$a
        b_curr <- init$b
        
        if (s > 1) {
          # Add log-normal perturbation for multiple starts
          a_curr <- pmax(pmin(a_curr * exp(rnorm(1, 0, 0.1)), 1.0 - eps - 1e-6), eps + 1e-6)
          b_curr <- pmax(pmin(b_curr * exp(rnorm(1, 0, 0.1)), b_max - 1e-6), 1.0 + eps + 1e-6)
          
          if (enforce_order && b_curr < a_curr + order_gap) {
            b_curr <- min(b_max - 1e-6, a_curr + order_gap + 1e-3)
          }
        }
        
        alpha_curr <- alpha
        ll_old <- -Inf
        
        for (it in 1:max_iter) {
          # E step
          w <- .self$.posteriors(p, pi_curr, a_curr, b_curr, alpha_curr)
          
          # M step: pi
          pi_curr <- .self$.mstep_pi(w)
          
          # M step: a,b
          ab_new <- .self$.mstep_ab(p, w, a_curr, b_curr)
          a_curr <- ab_new[1]
          b_curr <- ab_new[2]
          
          # M step: alpha
          alpha_curr <- .self$.mstep_alpha(p, w, a_curr, b_curr)
          
          # Monitor log likelihood (with regularization)
          ll_new <- .self$.loglik(p, pi_curr, a_curr, b_curr, alpha_curr)
          
          if (abs(ll_new - ll_old) < tol) {
            break
          }
          
          # If occasional decrease, slightly adjust alpha grid and continue
          if (ll_new < ll_old - 1e-8) {
            alpha_curr <- .self$.mstep_alpha(p, w, a_curr, b_curr)
          }
          
          ll_old <- ll_new
        }
        
        if (is.null(best) || ll_old > best$ll) {
          best <- list(pi = pi_curr, a = a_curr, b = b_curr, alpha = alpha_curr, ll = ll_old)
        }
      }
      
      # Store results
      pi_ <<- best$pi
      a <<- best$a
      b <<- best$b
      alpha <<- best$alpha
      loglik_ <<- best$ll
      posteriors_ <<- .self$.posteriors(p, pi_, a, b, alpha)
      
      return(.self)
    },
    
    score = function(p) {
      "Compute log likelihood for given p-values"
      p <- as.numeric(p)
      return(.self$.loglik(p, pi_, a, b, alpha))
    },
    
    predict_proba = function(p = NULL) {
      "Predict posterior probabilities for mixture components"
      if (is.null(p)) {
        return(posteriors_)
      }
      p <- as.numeric(p)
      return(.self$.posteriors(p, pi_, a, b, alpha))
    },
    
    predict_labels = function(p = NULL) {
      "Predict most likely component labels"
      proba <- predict_proba(p)
      return(apply(proba, 1, which.max))
    },
    
    print_summary = function() {
      "Print fitted model summary"
      cat("----- Mixture-of-p (Beta(a,b)) EM Results -----\n")
      cat(sprintf("alpha = %.6f\n", alpha))
      cat(sprintf("a     = %.6f\n", a))
      cat(sprintf("b     = %.6f\n", b))
      
      component_names <- c(
        "U(0,1) (True, Unbiased)",
        "U(0,α) (True, Biased)", 
        "Beta(a,b) (False, Unbiased)",
        "TruncBeta (False, Biased)"
      )
      
      for (j in 1:4) {
        cat(sprintf("π%d = %7.4f   %s\n", j, pi_[j], component_names[j]))
      }
      
      cat(sprintf("loglik = %.3f\n", loglik_))
      cat("-----------------------------------------------\n")
    }
  )
)

#' Create and fit a PValueMixture model
#' 
#' @param p Numeric vector of p-values in (0,1)
#' @param ... Additional parameters passed to PValueMixture$new()
#' @return Fitted PValueMixture object
#' @export
fit_pvalue_mixture <- function(p, ...) {
  model <- PValueMixture$new(...)
  model$fit(p)
  return(model)
}

# Example usage and testing functions
if (FALSE) {
  # Generate some test data
  set.seed(123)
  n_total <- 1000
  n_true_null <- 700
  n_alt <- 300
  
  # True null: U(0,1)
  p_null <- runif(n_true_null, 0, 1)
  
  # Alternative: mixture of small p-values
  p_alt <- rbeta(n_alt, 0.3, 2.0)  # Beta(0.3, 2.0) gives small p-values
  
  # Combine
  p_values <- c(p_null, p_alt)
  p_values <- p_values[p_values > 0 & p_values < 1]  # Ensure (0,1)
  
  # Fit model
  model <- fit_pvalue_mixture(p_values)
  model$print_summary()
  
  # Predictions
  posteriors <- model$predict_proba()
  labels <- model$predict_labels()
  
  cat("Predicted component assignments (first 20):\n")
  print(labels[1:20])
}
