import optuna
s = optuna.load_study(study_name="track1_cv", storage="sqlite:///results/track1_cv.db")

print(s.best_value)                          # best mean weighted F1 across the 5 folds
print(s.best_params)                         # the winning hyperparameters
print(s.best_trial.user_attrs["fold_scores"])  # its 5 per-fold scores

df = s.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs", "duration"))
print(df.sort_values("value", ascending=False).to_string())