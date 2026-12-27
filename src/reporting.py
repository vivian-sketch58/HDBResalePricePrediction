"""Artifact persistence: saves models, metrics, plots, and analysis to disk."""
# Standard library imports
import json
import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Related third-party imports
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


class Reporting:
    """
    Writes all output artifacts for one pipeline run to a single directory.

    Artifacts produced
    ------------------
    model_<name>.joblib       serialised best-model pipeline (joblib)
    metrics.json              validation metrics for every candidate model
    predictions_test.csv      y_true, y_pred, residual for the test set
    residual_summary.json     descriptive statistics of test residuals
    residual_analysis.png     histogram + residuals-vs-fitted scatter
    feature_importances.csv   full ranked importance table
    feature_importances.png   horizontal bar chart of top N features
    """

    def __init__(self, output_dir: str = "./outputs"):
        """Create the output directory (and any parents) if it doesn't already exist."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Run provenance
    # ------------------------------------------------------------------

    def save_run_config(
        self,
        config: Dict[str, Any],
        best_model_name: str,
        best_params: Dict[str, Any],
    ) -> None:
        """Save a JSON record of the config, chosen model, and its hyperparameters.

        Written to run_config.json alongside other artifacts so any run can be
        reproduced exactly from the config and the saved model file.

        Args:
            config (Dict[str, Any]): Full config dict loaded from config.yaml.
            best_model_name (str): Name of the model selected as best.
            best_params (Dict[str, Any]): Hyperparameters of the winning regressor.
        """
        record = {
            "best_model": best_model_name,
            "best_params": best_params,
            "config": config,
        }
        path = self.output_dir / "run_config.json"
        with open(path, "w") as f:
            json.dump(record, f, indent=2, default=str)
        logger.info("Run config saved → '%s'.", path)

    # ------------------------------------------------------------------
    # Model persistence
    # ------------------------------------------------------------------

    def save_model(self, pipeline: Pipeline, model_name: str) -> None:
        """Serialise the fitted pipeline with joblib."""
        safe = model_name.replace(" ", "_").replace("(", "").replace(")", "")
        path = self.output_dir / f"model_{safe}.joblib"
        joblib.dump(pipeline, path)
        logger.info("Model saved → '%s'.", path)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def save_metrics(self, all_metrics: Dict[str, Dict[str, float]]) -> None:
        """Write the full model comparison table to JSON."""
        path = self.output_dir / "metrics.json"
        with open(path, "w") as f:
            json.dump(all_metrics, f, indent=2)
        logger.info("All model metrics saved → '%s'.", path)

    # ------------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------------

    def save_predictions(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
    ) -> None:
        """Save y_true, y_pred, and residual for the test set to CSV."""
        df = pd.DataFrame({
            "y_true":   y_true.values,
            "y_pred":   y_pred,
            "residual": y_pred - y_true.values,
        })
        path = self.output_dir / "predictions_test.csv"
        df.to_csv(path, index=False)
        logger.info("Test predictions saved → '%s': %d rows.", path, len(df))

    # ------------------------------------------------------------------
    # Residual analysis
    # ------------------------------------------------------------------

    def save_residual_analysis(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        model_name: str,
    ) -> None:
        """
        Compute residual summary statistics and produce a two-panel diagnostic plot.

        Left panel  — histogram of residuals with a zero reference line.
        Right panel — residuals vs fitted values to surface heteroscedasticity.

        Summary stats (mean, std, min, max, skewness, excess kurtosis) are
        written to residual_summary.json alongside the plot.
        """
        residuals = pd.Series(y_pred - y_true.values, name="residual")

        summary = {
            "count":    int(len(residuals)),
            "mean":     round(float(residuals.mean()), 2),
            "std":      round(float(residuals.std()), 2),
            "min":      round(float(residuals.min()), 2),
            "max":      round(float(residuals.max()), 2),
            "skewness": round(float(residuals.skew()), 4),
            "kurtosis": round(float(residuals.kurt()), 4),
        }
        logger.info("Residual summary (%s): %s", model_name, summary)

        json_path = self.output_dir / "residual_summary.json"
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.hist(residuals, bins=60, edgecolor="white", linewidth=0.3)
        ax1.axvline(0, color="crimson", linestyle="--", linewidth=1.2)
        ax1.set_xlabel("Residual (SGD)")
        ax1.set_ylabel("Count")
        ax1.set_title(f"Residual Distribution — {model_name}")

        ax2.scatter(y_pred, residuals, alpha=0.25, s=4, rasterized=True)
        ax2.axhline(0, color="crimson", linestyle="--", linewidth=1.2)
        ax2.set_xlabel("Fitted Value (SGD)")
        ax2.set_ylabel("Residual (SGD)")
        ax2.set_title(f"Residuals vs Fitted — {model_name}")

        plt.tight_layout()
        plot_path = self.output_dir / "residual_analysis.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(
            "Residual analysis saved → summary: '%s', plot: '%s'.",
            json_path, plot_path,
        )

    # ------------------------------------------------------------------
    # Segment-level error analysis
    # ------------------------------------------------------------------

    def save_segment_errors(
        self,
        X_test: pd.DataFrame,
        y_true: pd.Series,
        y_pred: np.ndarray,
        segment_columns: list,
    ) -> None:
        """
        Break down prediction errors by each segment column and save results.

        For every column in segment_columns, produces:
          segment_errors_<col>.csv   — count, MAE, RMSE, median actual price,
                                       and mae_pct (MAE as % of median actual)
                                       sorted by MAE descending
          segment_errors_<col>.png   — horizontal bar chart of MAE per segment,
                                       annotated with per-segment sample counts

        mae_pct normalises absolute error by the segment's own median price so
        that cheap and expensive segments can be compared on a level footing.

        Segment columns not present in X_test are skipped with a warning.
        """
        available = [c for c in segment_columns if c in X_test.columns]
        missing   = [c for c in segment_columns if c not in X_test.columns]
        if missing:
            logger.warning(
                "Segment columns not found in X_test, skipping: %s", missing
            )
        if not available:
            return

        base = pd.DataFrame({
            "y_true":    y_true.values,
            "abs_error": np.abs(y_pred - y_true.values),
            "sq_error":  (y_pred - y_true.values) ** 2,
        }, index=X_test.index)

        for col in available:
            joined = pd.concat([X_test[[col]], base], axis=1)

            grp = (
                joined.groupby(col)
                .agg(
                    count      =("y_true",    "count"),
                    mae        =("abs_error", "mean"),
                    mse        =("sq_error",  "mean"),
                    median_actual=("y_true",  "median"),
                )
                .reset_index()
            )
            grp["rmse"]    = np.sqrt(grp["mse"])
            grp["mae_pct"] = (grp["mae"] / grp["median_actual"] * 100).round(2)
            grp = (
                grp.drop(columns="mse")
                   .sort_values("mae", ascending=False)
                   .reset_index(drop=True)
            )

            csv_path = self.output_dir / f"segment_errors_{col}.csv"
            grp.to_csv(csv_path, index=False)

            n_bars = len(grp)
            fig, ax = plt.subplots(figsize=(10, max(4, n_bars * 0.42)))
            y_pos  = np.arange(n_bars)
            ax.barh(y_pos, grp["mae"].iloc[::-1])
            ax.set_yticks(y_pos)
            ax.set_yticklabels(grp[col].iloc[::-1])
            ax.set_xlabel("MAE (SGD)")
            ax.set_title(f"Mean Absolute Error by {col}")

            for i, row in enumerate(grp.iloc[::-1].itertuples()):
                ax.text(
                    row.mae * 0.01, i,
                    f"n={row.count:,}  ({row.mae_pct:.1f}%)",
                    va="center", fontsize=8,
                )

            plt.tight_layout()
            plot_path = self.output_dir / f"segment_errors_{col}.png"
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            logger.info(
                "Segment errors for '%s' saved → '%s', '%s'.",
                col, csv_path, plot_path,
            )

    # ------------------------------------------------------------------
    # Explainability
    # ------------------------------------------------------------------

    def save_feature_importances(
        self,
        pipeline: Pipeline,
        model_name: str,
        top_n: int = 20,
    ) -> None:
        """
        Extract and save feature importances from the fitted pipeline.

        Dispatches on regressor type:
          RandomForest  → feature_importances_ (mean decrease in impurity)
          Linear models → |coef_| (absolute value of standardised coefficients)
          DummyRegressor or other → skipped

        A CSV with all features is always written; a horizontal bar chart of
        the top_n features is saved as a PNG.

        Feature names are taken from preprocessor.get_feature_names_out(),
        then filtered by the selector's support mask when a selector step
        is present.
        """
        if "preprocessor" not in pipeline.named_steps:
            logger.info(
                "Pipeline '%s' has no preprocessor — skipping feature importances.",
                model_name,
            )
            return

        all_names = np.array(
            pipeline.named_steps["preprocessor"].get_feature_names_out()
        )
        if "selector" in pipeline.named_steps:
            mask = pipeline.named_steps["selector"].get_support()
            feature_names = all_names[mask]
        else:
            feature_names = all_names

        regressor = pipeline.named_steps["regressor"]

        if hasattr(regressor, "feature_importances_"):
            importances = regressor.feature_importances_
            importance_label = "MDI Importance (Random Forest)"
        elif hasattr(regressor, "coef_"):
            importances = np.abs(regressor.coef_).flatten()
            importance_label = "|Coefficient| (standardised input)"
        else:
            logger.info(
                "Regressor in '%s' exposes no importances — skipping.",
                model_name,
            )
            return

        df = (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

        csv_path = self.output_dir / "feature_importances.csv"
        df.to_csv(csv_path, index=False)

        n = min(top_n, len(df))
        top = df.head(n)

        fig, ax = plt.subplots(figsize=(10, max(4, n * 0.38)))
        ax.barh(top["feature"].iloc[::-1], top["importance"].iloc[::-1])
        ax.set_xlabel(importance_label)
        ax.set_title(f"Top {n} Features — {model_name}")
        plt.tight_layout()

        plot_path = self.output_dir / "feature_importances.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(
            "Feature importances saved → table: '%s' (%d features), plot: '%s'.",
            csv_path, len(df), plot_path,
        )
