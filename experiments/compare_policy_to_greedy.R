# R counterpart to compare_policy_to_greedy.py.

# Example:
#   Rscript experiments/compare_policy_to_greedy.R --input evaluation.csv --learned ma2c
#   Rscript experiments/compare_policy_to_greedy.R --input evaluation.csv \
#     --learned ia2c --baseline greedy --fail-on-unfair

options(stringsAsFactors = FALSE)

parse_args <- function(args) {
  result <- list(
    input = NULL,
    learned = "ma2c",
    baseline = "greedy",
    metrics = c("mean_travel_time", "mean_waiting_time", "mean_queue_length", "throughput"),
    higher_is_better = "throughput",
    match_columns = NULL,
    output_dir = NULL,
    fail_on_unfair = FALSE
  )
  vector_options <- c("metrics", "higher-is-better", "match-columns")
  i <- 1L
  while (i <= length(args)) {
    arg <- args[[i]]
    if (arg == "--fail-on-unfair") { result$fail_on_unfair <- TRUE; i <- i + 1L; next }
    if (arg == "--help" || arg == "-h") {
      cat("Usage: compare_policy_to_greedy.R --input CSV [options]\n")
      quit(save = "no", status = 0)
    }
    if (!startsWith(arg, "--") || i == length(args)) {
      stop("Unexpected or incomplete argument: ", arg, call. = FALSE)
    }
    key <- substring(arg, 3L)
    if (key %in% vector_options) {
      j <- i + 1L; values <- character()
      while (j <= length(args) && !startsWith(args[[j]], "--")) {
        values <- c(values, args[[j]]); j <- j + 1L
      }
      if (!length(values)) stop("Expected one or more values after --", key, call. = FALSE)
      if (key == "metrics") result$metrics <- values
      if (key == "higher-is-better") result$higher_is_better <- values
      if (key == "match-columns") result$match_columns <- values
      i <- j; next
    }
    value <- args[[i + 1L]]
    if (key == "input") result$input <- value
    else if (key == "learned") result$learned <- value
    else if (key == "baseline") result$baseline <- value
    else if (key == "output-dir") result$output_dir <- value
    else stop("Unknown option: --", key, call. = FALSE)
    i <- i + 2L
  }
  if (is.null(result$input)) stop("Required option missing: --input CSV", call. = FALSE)
  result
}

normalize <- function(x) gsub("[^a-z0-9]", "", tolower(trimws(as.character(x))))

aliases <- list(
  algorithm = c("algorithm", "agent", "controller", "method"),
  seed = c("seed", "randomseed", "evaluationseed"),
  mean_travel_time = c("meantraveltime", "averagetraveltime", "avgtraveltime", "traveltime"),
  mean_waiting_time = c("meanwaitingtime", "averagewaitingtime", "avgwaitingtime", "waitingtime", "waittime"),
  mean_queue_length = c("meanqueuelength", "averagequeuelength", "avgqueuelength", "queuelength"),
  throughput = c("throughput", "vehiclescompleted", "completedvehicles", "departedvehicles")
)

resolve_column <- function(headers, requested) {
  wanted <- normalize(requested)
  candidates <- aliases[[wanted]]
  if (is.null(candidates)) candidates <- wanted
  hit <- which(normalize(headers) == wanted | normalize(headers) %in% candidates)
  if (length(hit)) headers[[hit[[1L]]]] else NULL
}

finite_number <- function(value) {
  x <- suppressWarnings(as.numeric(value))
  if (length(x) != 1L || !is.finite(x)) NA_real_ else x
}

safe_mean <- function(x) { x <- x[is.finite(x)]; if (!length(x)) NA_real_ else mean(x) }
safe_sd   <- function(x) { x <- x[is.finite(x)]; if (length(x) < 2L) NA_real_ else stats::sd(x) }

records_to_df <- function(records, fixed_columns = character()) {
  if (!length(records)) {
    return(as.data.frame(setNames(replicate(length(fixed_columns), logical(0), simplify = FALSE), fixed_columns)))
  }
  columns <- unique(c(fixed_columns, unlist(lapply(records, names), use.names = FALSE)))
  output <- lapply(records, function(record) {
    row <- as.list(rep(NA, length(columns))); names(row) <- columns
    for (name in names(record)) row[[name]] <- record[[name]]
    as.data.frame(row, stringsAsFactors = FALSE, check.names = FALSE)
  })
  do.call(rbind, output)
}

run_comparison <- function(args) {
  input <- normalizePath(args$input, mustWork = TRUE)
  data <- read.csv(input, check.names = FALSE, stringsAsFactors = FALSE, na.strings = c("", "NA"))
  headers <- names(data)

  algorithm_col <- resolve_column(headers, "algorithm")
  seed_col <- resolve_column(headers, "seed")
  if (is.null(algorithm_col)) stop("Input must have an algorithm/agent/controller/method column.", call. = FALSE)
  if (is.null(seed_col)) stop("Input must have a seed column; this comparison requires per-seed pairing.", call. = FALSE)
  if (normalize(args$learned) == normalize(args$baseline)) {
    stop("Learned and baseline labels must differ.", call. = FALSE)
  }

  default_match <- c("seed", "scenario", "demand_id", "demand_file", "network", "simulator",
                     "simulator_version", "config_hash", "control_interval_sec", "objective",
                     "episode_length_sec")
  requested <- args$match_columns
  if (is.null(requested)) {
    requested <- default_match[vapply(default_match, function(x) !is.null(resolve_column(headers, x)), logical(1))]
  }

  match_columns <- character(); missing_requested <- character()
  for (name in requested) {
    resolved <- resolve_column(headers, name)
    if (!is.null(resolved) && !(resolved %in% match_columns)) match_columns <- c(match_columns, resolved)
    else if (is.null(resolved)) missing_requested <- c(missing_requested, name)
  }
  if (!(seed_col %in% match_columns)) match_columns <- c(seed_col, match_columns)

  metric_columns <- list()
  for (metric in args$metrics) {
    column <- resolve_column(headers, metric)
    if (!is.null(column)) metric_columns[[metric]] <- column
  }
  if (!length(metric_columns)) stop("None of the requested metric columns are present in the input CSV.", call. = FALSE)

  learned_label <- normalize(args$learned); baseline_label <- normalize(args$baseline)
  indexed <- list(); indexed[[learned_label]] <- list(); indexed[[baseline_label]] <- list()
  dropped_missing <- 0L
  row_alg <- normalize(data[[algorithm_col]])

  for (i in seq_len(nrow(data))) {
    label <- row_alg[[i]]
    if (!(label %in% names(indexed))) next
    key <- vapply(match_columns, function(col) trimws(as.character(data[[col]][[i]])), character(1))
    if (any(is.na(key) | key == "")) { dropped_missing <- dropped_missing + 1L; next }
    key_str <- paste(key, collapse = "\034")
    if (is.null(indexed[[label]][[key_str]])) indexed[[label]][[key_str]] <- list()
    indexed[[label]][[key_str]][[length(indexed[[label]][[key_str]]) + 1L]] <- i
  }

  issues <- character()
  if (length(missing_requested)) {
    issues <- c(issues, paste("Requested matching fields were absent:", paste(missing_requested, collapse = ", ")))
  }
  context_needed <- c("scenario", "demandid", "demandfile", "network", "simulator",
                      "simulatorversion", "confighash")
  absent_context <- setdiff(context_needed, normalize(match_columns))
  if (length(absent_context)) {
    issues <- c(issues, paste("Fairness metadata is incomplete; missing matching fields:",
                              paste(absent_context, collapse = ", ")))
  }
  if (dropped_missing > 0L) {
    issues <- c(issues, paste("Excluded", dropped_missing, "relevant row(s) with missing matching-key values."))
  }

  common <- intersect(names(indexed[[learned_label]]), names(indexed[[baseline_label]]))
  paired_keys <- character(); duplicate_keys <- 0L
  for (key in common) {
    if (length(indexed[[learned_label]][[key]]) == 1L && length(indexed[[baseline_label]][[key]]) == 1L) {
      paired_keys <- c(paired_keys, key)
    } else duplicate_keys <- duplicate_keys + 1L
  }
  if (duplicate_keys > 0L) {
    issues <- c(issues, paste("Excluded", duplicate_keys,
                              "duplicate matching key(s); each controller must have exactly one row per key."))
  }
  if (!length(paired_keys)) {
    issues <- c(issues, paste("No unambiguous per-seed pairs found for", args$learned, "versus", args$baseline))
  }

  higher_is_better <- normalize(args$higher_is_better)
  fairness <- if (!length(absent_context) && !length(missing_requested)) "complete" else "incomplete"

  paired_records <- list(); summary_records <- list()

  for (metric in names(metric_columns)) {
    column <- metric_columns[[metric]]
    improvements <- numeric(); learned_values <- numeric(); baseline_values <- numeric()
    undefined_percent <- 0L
    is_higher <- normalize(metric) %in% higher_is_better

    for (key in paired_keys) {
      li <- indexed[[learned_label]][[key]][[1L]]
      bi <- indexed[[baseline_label]][[key]][[1L]]
      lv <- finite_number(data[[column]][[li]])
      bv <- finite_number(data[[column]][[bi]])
      if (is.na(lv) || is.na(bv)) next
      delta <- if (is_higher) lv - bv else bv - lv
      percent <- if (bv == 0) NA_real_ else delta / abs(bv) * 100
      if (is.na(percent)) undefined_percent <- undefined_percent + 1L else improvements <- c(improvements, percent)
      learned_values <- c(learned_values, lv); baseline_values <- c(baseline_values, bv)

      record <- list(
        learned = args$learned, baseline = args$baseline, metric = metric,
        direction = if (is_higher) "higher_is_better" else "lower_is_better",
        learned_value = lv, baseline_value = bv, improvement_percent = percent,
        pair_status = if (fairness == "complete") "paired" else "paired_metadata_incomplete"
      )
      key_values <- strsplit(key, "\034", fixed = TRUE)[[1L]]
      for (j in seq_along(match_columns)) record[[match_columns[[j]]]] <- key_values[[j]]
      paired_records[[length(paired_records) + 1L]] <- record
    }

    summary_records[[length(summary_records) + 1L]] <- list(
      learned = args$learned, baseline = args$baseline, metric = metric,
      direction = if (is_higher) "higher_is_better" else "lower_is_better",
      paired_n = length(learned_values),
      mean_learned = safe_mean(learned_values),
      mean_baseline = safe_mean(baseline_values),
      mean_improvement_percent = safe_mean(improvements),
      sample_sd_improvement_percent = safe_sd(improvements),
      zero_baseline_percent_undefined = undefined_percent,
      fairness_metadata = fairness
    )
  }

  paired_fixed <- c("learned", "baseline", "metric", "direction", "learned_value", "baseline_value",
                    "improvement_percent", "pair_status", match_columns)
  summary_fixed <- c("learned", "baseline", "metric", "direction", "paired_n", "mean_learned",
                     "mean_baseline", "mean_improvement_percent", "sample_sd_improvement_percent",
                     "zero_baseline_percent_undefined", "fairness_metadata")
  paired_df <- records_to_df(paired_records, paired_fixed)
  summary_df <- records_to_df(summary_records, summary_fixed)

  out_dir <- args$output_dir
  if (is.null(out_dir)) out_dir <- file.path(dirname(input), "greedy_comparison")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

  if (nrow(paired_df) > 0L) {
    write.csv(paired_df, file.path(out_dir, "paired_results.csv"), row.names = FALSE, na = "")
  } else {
    writeLines("", file.path(out_dir, "paired_results.csv"))
  }
  write.csv(summary_df, file.path(out_dir, "summary.csv"), row.names = FALSE, na = "")

  format_num <- function(x) if (length(x) == 0L || is.na(x)) "NA" else sprintf("%.2f", as.numeric(x))
  report <- c(
    "# Learned policy vs greedy baseline", "",
    paste0("- Input results: `", input, "`"),
    paste0("- Learned policy label: `", args$learned, "`"),
    paste0("- Baseline label: `", args$baseline, "`"),
    paste0("- Pairing columns: ", paste(sprintf("`%s`", match_columns), collapse = ", ")), "",
    "> This report uses only observed CSV rows. It does not run the simulator or establish that a run completed. A positive improvement means the learned policy is better in the metric's stated direction. Validate the underlying experiment settings before interpreting the comparison.", "",
    "## Paired results summary", "",
    "| Metric | Direction | Paired n | Learned mean | Greedy mean | Mean improvement (%) | Sample SD (%) | Fairness metadata |",
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"
  )
  for (i in seq_len(nrow(summary_df))) {
    r <- summary_df[i, , drop = FALSE]
    report <- c(report, sprintf("| %s | %s | %s | %s | %s | %s | %s | %s |",
      r$metric, r$direction, r$paired_n, format_num(r$mean_learned),
      format_num(r$mean_baseline), format_num(r$mean_improvement_percent),
      format_num(r$sample_sd_improvement_percent), r$fairness_metadata))
  }
  report <- c(report, "", "## Data and fairness checks", "")
  if (length(issues)) report <- c(report, paste0("- **Check:** ", issues))
  else report <- c(report, "- No pairing issues detected for the configured fields. This is not proof of fairness.")
  report <- c(report, "",
    "## Interpretation notes", "",
    "- Travel time, waiting time, and queue length default to lower-is-better; throughput defaults to higher-is-better.",
    "- Improvement is computed per paired seed against greedy: `(greedy - learned) / |greedy| × 100` for lower-is-better, and `(learned - greedy) / |greedy| × 100` for higher-is-better.",
    "- Zero baseline values make percentage improvement undefined. Sample SD is NA with fewer than two defined paired improvements.",
    "- Pairing requires exactly one row for each controller per matching key. Duplicated keys are excluded, not averaged.",
    "- Fairness metadata is marked complete only when scenario, demand, network, simulator/version, and config-hash fields are present as matching columns. Matching values do not prove identical execution.",
    "- Only the learned and greedy labels are analyzed. Add no other baseline to the report unless it has actually been run and its results are included in the CSV.", "")
  writeLines(report, file.path(out_dir, "report.md"), useBytes = TRUE)

  message("Paired result rows: ", nrow(paired_df))
  message("Summary: ", file.path(out_dir, "summary.csv"))
  message("Report: ", file.path(out_dir, "report.md"))

  if (args$fail_on_unfair && (length(issues) > 0L || nrow(paired_df) == 0L)) return(1L)
  0L
}

status <- tryCatch({
  args <- parse_args(commandArgs(trailingOnly = TRUE))
  run_comparison(args)
}, error = function(e) {
  message("Error: ", conditionMessage(e))
  2L
})

quit(save = "no", status = status)









Pairing: seed + available default context columns; exactly one row per controller per key; duplicates excluded.

Improvement %: lower-is-better (greedy − learned)/|greedy|·100, higher-is-better (learned − greedy)/|greedy|·100; NA when greedy = 0 (counted in zero_baseline_percent_undefined).

SD: sample SD (n−1), NA for n<2.
