# LendingClub Loan Analysis — Policy Evaluation & Borrower Clustering
#
# Two linked analyses over historical LendingClub loan data:
#   1. Policy evaluation: defines two loan-approval policies (a growth-oriented
#      "Policy A" and a stricter "Policy B") and tests whether either beats a
#      no-policy control on Expected Revenue, using ANOVA + Welch t-tests.
#   2. Borrower clustering: a hybrid hierarchical + K-means segmentation into
#      three borrower risk profiles, then re-evaluates the policies within
#      each segment (revealing that a single uniform policy is suboptimal).
#
# Outputs (written to data/ and results/) feed into src/neural_network.py,
# which trains a PyTorch default-prediction model on the same borrower base.
#
# Usage:
#   Rscript src/policy_and_clustering.R [path/to/raw_loans.csv]
#   (defaults to data/sample_raw_loans.csv if no path is given)
#
# See README.md for the full write-up and results.

suppressMessages({
  library(tidyverse)
  library(factoextra)
  library(cluster)
  library(effectsize)
})

args <- commandArgs(trailingOnly = TRUE)
input_path <- if (length(args) >= 1) args[1] else "data/sample_raw_loans.csv"
dir.create("results", showWarnings = FALSE)
dir.create("data", showWarnings = FALSE)

cat("Reading:", input_path, "\n")
Loan <- read_delim(input_path, delim = ",", guess_max = 1e4, show_col_types = FALSE)

# ── Expected Revenue (the OEC for policy evaluation) ─────────────────────────
# Performing loans earn (installment x term) - principal; defaulted loans lose
# the full principal. Rejected loans (under a policy) contribute zero.
Loan <- Loan %>%
  mutate(Expected_Rev = ifelse(loan_is_bad == 0, installment * term - loan_amnt, -loan_amnt))

# ── Data cleaning ──────────────────────────────────────────────────────────
Loan_2 <- Loan %>%
  select(-desc, -mths_since_last_delinq, -mths_since_last_record, -next_pymnt_d,
         -mths_since_last_major_derog, -tot_coll_amt, -tot_cur_bal, -total_credit_rv) %>%
  filter(loan_status != "Current") %>%                      # only finalised outcomes
  select(id, loan_amnt, term, int_rate, grade, emp_length, annual_inc,
         verification_status, purpose, dti, delinq_2yrs, total_pymnt,
         loan_is_bad, Expected_Rev) %>%
  filter(!is.na(emp_length)) %>%
  mutate(loan_is_bad = ifelse(loan_is_bad == "TRUE", 1, 0)) %>%
  mutate(delinq_2yrs_bins = cut(delinq_2yrs, breaks = c(-Inf, 4, Inf),
                                  labels = c("0-4", "5+"), right = TRUE))

cat("Cleaned dataset:", nrow(Loan_2), "loans\n")

# =============================================================================
# Q1 — POLICY DEFINITION & EVALUATION
# =============================================================================
# Policy A (Growth-Oriented): broad approval — targets interest revenue.
# Policy B (Risk-Averse): stricter interest-rate cap (3rd quartile of rates) —
# targets portfolio stability. Both share DTI <= 31 (industry affordability
# norm) and <= 4 delinquencies in the last 2 years.

Loan_2 <- Loan_2 %>%
  mutate(policy_A_pred = ifelse(int_rate <= 18 & dti <= 31 & delinq_2yrs_bins == "0-4", 0, 1),
         policy_B_pred = ifelse(int_rate <= 16.3 & dti <= 31 & delinq_2yrs_bins == "0-4", 0, 1)) %>%
  mutate(policy_A_Expected_Rev = case_when(
           policy_A_pred == 0 & loan_is_bad == 0 ~ Expected_Rev,
           policy_A_pred == 0 & loan_is_bad == 1 ~ -loan_amnt, TRUE ~ 0),
         policy_B_Expected_Rev = case_when(
           policy_B_pred == 0 & loan_is_bad == 0 ~ Expected_Rev,
           policy_B_pred == 0 & loan_is_bad == 1 ~ -loan_amnt, TRUE ~ 0))

financial_summary <- tibble(
  Metric = c("Approval Rate", "Portfolio Default Rate", "Total Interest Revenue",
             "Total Principal Loss", "Total Expected Revenue (OEC)"),
  Policy_A = c(
    mean(Loan_2$policy_A_pred == 0),
    sum(Loan_2$policy_A_pred == 0 & Loan_2$loan_is_bad == 1) / sum(Loan_2$policy_A_pred == 0),
    sum(Loan_2$policy_A_Expected_Rev[Loan_2$policy_A_pred == 0 & Loan_2$loan_is_bad == 0]),
    sum(Loan_2$policy_A_Expected_Rev[Loan_2$policy_A_pred == 0 & Loan_2$loan_is_bad == 1]),
    sum(Loan_2$policy_A_Expected_Rev)),
  Policy_B = c(
    mean(Loan_2$policy_B_pred == 0),
    sum(Loan_2$policy_B_pred == 0 & Loan_2$loan_is_bad == 1) / sum(Loan_2$policy_B_pred == 0),
    sum(Loan_2$policy_B_Expected_Rev[Loan_2$policy_B_pred == 0 & Loan_2$loan_is_bad == 0]),
    sum(Loan_2$policy_B_Expected_Rev[Loan_2$policy_B_pred == 0 & Loan_2$loan_is_bad == 1]),
    sum(Loan_2$policy_B_Expected_Rev))
)
cat("\n── Table 1: Financial Evaluation Summary ──\n")
print(financial_summary)
write_csv(financial_summary, "results/financial_evaluation_summary.csv")

# ── Statistical significance: does either policy beat the control? ─────────
Loan_3 <- Loan_2 %>% select(id, Expected_Rev, policy_A_Expected_Rev, policy_B_Expected_Rev)
Loan_3_Analysis <- Loan_3 %>%
  pivot_longer(cols = c(Expected_Rev, policy_A_Expected_Rev, policy_B_Expected_Rev),
               names_to = "Variant", values_to = "Expected_Rev") %>%
  mutate(Variant = case_when(
    Variant == "Expected_Rev" ~ "Control",
    Variant == "policy_A_Expected_Rev" ~ "Policy A",
    Variant == "policy_B_Expected_Rev" ~ "Policy B"),
    Variant = factor(Variant, levels = c("Control", "Policy A", "Policy B")))

cat("\n── ANOVA: Expected Revenue ~ Variant ──\n")
anova_res <- aov(Expected_Rev ~ Variant, data = Loan_3_Analysis)
print(summary(anova_res))

cat("\n── Welch t-tests (each policy vs. control, and A vs. B) ──\n")
t_A_vs_control <- t.test(Expected_Rev ~ Variant, data = Loan_3_Analysis[Loan_3_Analysis$Variant != "Policy B", ], var.equal = FALSE)
t_B_vs_control <- t.test(Expected_Rev ~ Variant, data = Loan_3_Analysis[Loan_3_Analysis$Variant != "Policy A", ], var.equal = FALSE)
t_A_vs_B       <- t.test(Expected_Rev ~ Variant, data = Loan_3_Analysis[Loan_3_Analysis$Variant != "Control", ], var.equal = FALSE)
print(t_A_vs_control); print(t_B_vs_control); print(t_A_vs_B)

write_csv(Loan_3, "data/loan_policy_revenue.csv")
write_csv(Loan_2 %>% select(id, loan_amnt, term, int_rate, grade, emp_length,
                             annual_inc, verification_status, purpose, dti,
                             delinq_2yrs, loan_is_bad, Expected_Rev,
                             policy_A_pred, policy_B_pred),
          "data/loan_cleaned.csv")

# =============================================================================
# Q2 — BORROWER CLUSTER ANALYSIS
# =============================================================================
# Hybrid hierarchical (Ward's linkage) + K-means: hierarchical clustering on a
# sample gives well-separated initial centres, which then seed K-means on the
# full dataset (scalable, avoids K-means' sensitivity to random initialisation).

Loan_Q2 <- Loan_2
Sys.setlocale("LC_TIME", "C")
date_parsed <- as.Date(paste0("01-", Loan$earliest_cr_line), format = "%d-%b-%Y")
Loan$credit_history_years <- as.numeric(difftime(Sys.Date(), date_parsed, units = "days")) / 365
Loan$revol_util_num <- as.numeric(sub("%", "", Loan$revol_util))

Loan_Q2 <- Loan_Q2 %>%
  left_join(Loan %>% select(id, inq_last_6mths, revol_util_num, open_acc, total_acc, credit_history_years),
            by = "id") %>%
  rename(revol_util = revol_util_num) %>%
  mutate(revol_util = ifelse(is.na(revol_util), median(revol_util, na.rm = TRUE), revol_util))

Loan_cluster <- Loan_Q2 %>%
  select(loan_amnt, int_rate, annual_inc, emp_length, dti, inq_last_6mths,
         revol_util, open_acc, total_acc, credit_history_years, delinq_2yrs)
Loan_scaled <- scale(Loan_cluster)

# Sample for hierarchical clustering (capped defensively — the real dataset
# comfortably exceeds 3,000 rows; this only matters for small demo runs).
set.seed(123)
sample_n <- min(3000, nrow(Loan_scaled))
sample_index <- sample(1:nrow(Loan_scaled), sample_n)
Loan_sample <- Loan_scaled[sample_index, ]

dist_matrix <- dist(Loan_sample, method = "euclidean")
Hierar_cl <- hclust(dist_matrix, method = "ward.D2")
fit <- cutree(Hierar_cl, k = 3)
hcentres <- aggregate(x = Loan_sample, by = list(cluster = fit), FUN = "mean")
init_centers <- as.matrix(hcentres[, -1, drop = FALSE])

set.seed(55)
km_hc_init <- kmeans(Loan_scaled, centers = init_centers, nstart = 25)
Loan_cluster$cluster <- km_hc_init$cluster

cat("\n── Cluster sizes ──\n")
print(table(Loan_cluster$cluster))
print(round(prop.table(table(Loan_cluster$cluster)) * 100, 1))

Loan_Q2$cluster <- factor(km_hc_init$cluster, levels = c(1, 2, 3))

bad_rate <- Loan_Q2 %>%
  group_by(cluster) %>%
  summarise(n = n(), bad_loans = sum(loan_is_bad == 1), default_rate = mean(loan_is_bad))
cat("\n── Default rate by cluster ──\n")
print(bad_rate)

p1 <- ggplot(bad_rate, aes(x = cluster, y = default_rate, fill = cluster)) +
  geom_col() +
  geom_text(aes(label = scales::percent(default_rate, accuracy = 0.1)), vjust = -0.5, fontface = "bold") +
  labs(title = "Default Rate by Borrower Cluster", x = "Cluster", y = "Default Rate") +
  scale_y_continuous(labels = scales::percent, limits = c(0, max(bad_rate$default_rate) * 1.15)) +
  theme_minimal(base_size = 13) +
  guides(fill = "none")
ggsave("results/default_rate_by_cluster.png", p1, width = 7, height = 5, dpi = 150)

# ── Policy effectiveness by cluster ─────────────────────────────────────────
Loan_Q2final <- Loan_2 %>%
  select(id, Expected_Rev, policy_A_Expected_Rev, policy_B_Expected_Rev) %>%
  left_join(Loan_Q2 %>% select(id, cluster), by = "id")

plot_data <- Loan_Q2final %>%
  group_by(cluster) %>%
  summarise(Control = mean(Expected_Rev), Policy_A = mean(policy_A_Expected_Rev),
            Policy_B = mean(policy_B_Expected_Rev)) %>%
  pivot_longer(-cluster, names_to = "Policy", values_to = "Avg_Revenue")

p2 <- ggplot(plot_data, aes(x = factor(cluster), y = Avg_Revenue, fill = Policy)) +
  geom_col(position = "dodge") +
  geom_text(aes(label = round(Avg_Revenue)), position = position_dodge(width = 0.9), vjust = -0.3, size = 3) +
  labs(title = "Average Expected Revenue by Policy and Cluster",
       x = "Cluster (1 = Liquidity-Constrained, 2 = Highly Leveraged, 3 = Stable Low-Risk)",
       y = "Average Expected Revenue") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "top")
ggsave("results/policy_performance_by_cluster.png", p2, width = 8, height = 5.5, dpi = 150)

write_csv(plot_data, "results/policy_by_cluster.csv")
write_csv(Loan_Q2 %>% select(id, cluster), "data/loan_clusters.csv")

cat("\nDone. Outputs written to data/ (loan_cleaned.csv, loan_clusters.csv) and results/.\n")
cat("Run src/neural_network.py next to train the default-prediction model.\n")
