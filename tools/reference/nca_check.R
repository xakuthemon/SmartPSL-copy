# Optional check of Latentis' NCA against the R package NCA (Dul).
# Run from the repository root:  Rscript tools/reference/nca_check.R
# Needs: install.packages("NCA"). Reads packages/engine/test/fixtures/nca_scores.csv (unstandardized
# construct scores written by phase5_reference.py) and writes nca_r_results.csv, nca_r_bottleneck_ce_fdh.csv
# and nca_r_bottleneck_cr_fdh.csv next to it; packages/engine/test/phase5.test.ts then compares them
# with the engine (|diff| <= 0.0005; percentages within 0.05).
suppressMessages(library(NCA))
dir <- file.path("packages", "engine", "test", "fixtures")
d <- read.csv(file.path(dir, "nca_scores.csv"))
conds <- setdiff(names(d), "LOY")
m <- nca_analysis(d, conds, "LOY", ceilings = c("ce_fdh", "cr_fdh"), steps = 10,
                  bottleneck.x = "percentage.range", bottleneck.y = "percentage.range", test.rep = 0)
pick <- function(p, pattern, col) {
  r <- grep(pattern, rownames(p), ignore.case = TRUE)
  if (length(r) == 0) return(NA)
  suppressWarnings(as.numeric(gsub("%", "", p[r[1], col])))
}
rows <- list()
for (x in conds) {
  s <- m$summaries[[x]]
  p <- s$params
  g <- s$global
  add <- function(stat, v) rows[[length(rows) + 1]] <<- data.frame(condition = x, statistic = stat, value = v)
  add("scope", pick(g, "^Scope", 1))
  for (ce in c("ce_fdh", "cr_fdh")) {
    add(paste0(ce, "_zone"), pick(p, "^Ceiling zone", ce))
    add(paste0(ce, "_effect"), pick(p, "^Effect size", ce))
    add(paste0(ce, "_above"), pick(p, "above", ce))
    add(paste0(ce, "_accuracy"), pick(p, "^(c-)?accuracy", ce))
    add(paste0(ce, "_fit"), pick(p, "^Fit", ce))
  }
  add("cr_fdh_slope", pick(p, "^Slope", "cr_fdh"))
  add("cr_fdh_intercept", pick(p, "^Intercept", "cr_fdh"))
}
write.csv(do.call(rbind, rows), file.path(dir, "nca_r_results.csv"), row.names = FALSE)
for (ce in c("ce_fdh", "cr_fdh")) write.csv(m$bottlenecks[[ce]], file.path(dir, paste0("nca_r_bottleneck_", ce, ".csv")), row.names = FALSE)
cat("wrote", file.path(dir, "nca_r_*.csv"), "\n")
