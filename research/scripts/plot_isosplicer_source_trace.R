# Base-R rendering only. Inputs are saved observations, never a new simulation.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4L)
stored <- read.csv(args[1], check.names = FALSE)
hooks <- read.csv(args[2], check.names = FALSE)
events <- read.csv(args[3], check.names = FALSE)
reset_time <- events$time[events$event == "source_reset"]
counter_time <- events$time[events$event == "counter_increment"]
stopifnot(nrow(stored) == 233L, nrow(hooks) == 231L,
          length(reset_time) == 1L, length(counter_time) == 1L)
blue <- "#21618c"; orange <- "#b65b17"; green <- "#287a57"
markers <- function() {
  abline(v = reset_time, col = "#777777", lty = 2)
  abline(v = counter_time, col = "#8b6ba4", lty = 3)
}
png(args[4], width = 1800, height = 1800, res = 180,
    type = "quartz", bg = "white", pointsize = 11)
par(mfrow = c(3, 1), mar = c(4.2, 4.6, 2.0, 1.0),
    oma = c(4.3, 0, 3.0, 0), mgp = c(2.5, 0.6, 0),
    las = 1, bty = "l", tck = -0.015, family = "sans")
plot(hooks$time, hooks$position, type = "s", xlim = c(0, 232),
     ylim = c(0, 6000), col = blue, lwd = 2, xaxt = "n",
     xlab = "", ylab = "Position (nt)")
axis(1, at = c(0, 50, 100, 150, 200, 232), labels = FALSE)
markers()
mtext("(a) Copied source transcription progress", side = 3, adj = 0, font = 2)
legend("topleft", c("Post-hook position", "Source reset", "Counter increment"),
       col = c(blue, "#777777", "#8b6ba4"), lty = c(1, 2, 3),
       lwd = c(2, 1, 1), bty = "n", cex = 0.8)
plot(stored$time, stored$full, type = "n", xlim = c(0, 232),
     ylim = c(-0.08, 1.2), yaxt = "n", xaxt = "n", xlab = "", ylab = "Source counter")
axis(1, at = c(0, 50, 100, 150, 200, 232), labels = FALSE)
axis(2, at = c(0, 1), las = 1)
# Only the counter event is used for its step time. Saved grid samples are
# shown separately, respecting the native pre-crossing-event write convention.
lines(c(0, counter_time, 232), c(0, 1, 1), type = "s", col = blue, lwd = 2)
lines(stored$time, stored$alternative, type = "s", col = orange, lty = 2, lwd = 1.6)
points(stored$time, stored$full, pch = 16, cex = 0.25, col = "#21618c88")
markers()
mtext("(b) Source splicing-completion counters", side = 3, adj = 0, font = 2)
legend("topleft", c("Full topology: actual event", "Alternative topology", "Full topology: saved grid"),
       col = c(blue, orange, blue), lty = c(1, 2, NA), pch = c(NA, NA, 16),
       bty = "n", cex = 0.8)
matplot(stored$time, stored[c("u1", "u2", "tri")], type = "s",
        xlim = c(0, 232), col = c(blue, orange, green), lty = c(1, 2, 3),
        lwd = 2, xaxt = "n", xlab = "Source-model time", ylab = "Count minus initial")
axis(1, at = c(0, 50, 100, 150, 200, 232))
abline(h = 0, col = "#aaaaaa")
markers()
mtext("(c) Source free-factor deltas", side = 3, adj = 0, font = 2)
legend("bottomleft", c("u1", "u2", "tri"), col = c(blue, orange, green),
       lty = c(1, 2, 3), lwd = 2, bty = "n", horiz = TRUE, cex = 0.85)
mtext("SRSF6 source-default reference: one seed and one replicate", outer = TRUE, side = 3,
      line = 1.2, font = 2, cex = 1.05)
mtext("No experimental fit, isoform-frequency inference or validated physiological clock.",
      outer = TRUE, side = 1, line = 1.2, cex = 0.8)
mtext("Source counters do not establish cap/poly(A), 3-prime processing, RNA maturation or export.",
      outer = TRUE, side = 1, line = 2.3, cex = 0.8)
invisible(dev.off())
