"""Dashboard generation for comparative analysis and multi-stock visualization."""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from src.visualization.base import PlotGenerator
from src.visualization.time_series import TimeSeriesPlotter
from src.visualization.explanations import ExplanationPlotter
from src.utils.exceptions import VisualizationError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class DashboardGenerator(PlotGenerator):
    """Generator for comprehensive analysis dashboards and multi-stock comparisons."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.ts_plotter = TimeSeriesPlotter(config)
        self.exp_plotter = ExplanationPlotter(config)
    
    def create_multi_stock_comparison_dashboard(self, 
                                              stock_data: Dict[str, pd.DataFrame],
                                              predictions: Dict[str, np.ndarray],
                                              metrics: Dict[str, Dict[str, float]],
                                              title: str = "Multi-Stock Analysis Dashboard") -> go.Figure:
        """Create comprehensive multi-stock comparison dashboard.
        
        Args:
            stock_data: Dictionary of stock symbol -> DataFrame
            predictions: Dictionary of stock symbol -> predictions array
            metrics: Dictionary of stock symbol -> metrics dict
            title: Dashboard title
            
        Returns:
            Plotly figure with interactive dashboard
        """
        try:
            symbols = list(stock_data.keys())
            n_stocks = len(symbols)
            
            # Create subplots layout
            fig = make_subplots(
                rows=3, cols=2,
                subplot_titles=(
                    'Price Comparison', 'Prediction Accuracy',
                    'Performance Metrics', 'Volatility Analysis',
                    'Volume Comparison', 'Returns Distribution'
                ),
                specs=[
                    [{"secondary_y": False}, {"secondary_y": False}],
                    [{"secondary_y": False}, {"secondary_y": False}],
                    [{"secondary_y": True}, {"secondary_y": False}]
                ],
                vertical_spacing=0.08,
                horizontal_spacing=0.1
            )
            
            colors = px.colors.qualitative.Set1[:n_stocks]
            
            # 1. Price Comparison (normalized)
            for i, (symbol, data) in enumerate(stock_data.items()):
                # Normalize prices to start at 100
                normalized_prices = (data['close'] / data['close'].iloc[0]) * 100
                
                fig.add_trace(
                    go.Scatter(
                        x=data.index,
                        y=normalized_prices,
                        mode='lines',
                        name=f'{symbol} Price',
                        line=dict(color=colors[i], width=2),
                        legendgroup=symbol
                    ),
                    row=1, col=1
                )
            
            # 2. Prediction Accuracy Scatter
            for i, symbol in enumerate(symbols):
                if symbol in predictions and symbol in stock_data:
                    data = stock_data[symbol]
                    pred = predictions[symbol]
                    actual = data['close'].iloc[-len(pred):]
                    
                    fig.add_trace(
                        go.Scatter(
                            x=actual,
                            y=pred,
                            mode='markers',
                            name=f'{symbol} Predictions',
                            marker=dict(color=colors[i], size=6, opacity=0.7),
                            legendgroup=symbol,
                            showlegend=False
                        ),
                        row=1, col=2
                    )
            
            # Add perfect prediction line
            if predictions:
                all_actual = []
                all_pred = []
                for symbol in symbols:
                    if symbol in predictions and symbol in stock_data:
                        data = stock_data[symbol]
                        pred = predictions[symbol]
                        actual = data['close'].iloc[-len(pred):]
                        all_actual.extend(actual)
                        all_pred.extend(pred)
                
                if all_actual and all_pred:
                    min_val = min(min(all_actual), min(all_pred))
                    max_val = max(max(all_actual), max(all_pred))
                    
                    fig.add_trace(
                        go.Scatter(
                            x=[min_val, max_val],
                            y=[min_val, max_val],
                            mode='lines',
                            name='Perfect Prediction',
                            line=dict(color='red', dash='dash'),
                            showlegend=False
                        ),
                        row=1, col=2
                    )
            
            # 3. Performance Metrics Comparison
            if metrics:
                metric_names = list(next(iter(metrics.values())).keys())
                
                for metric in metric_names[:4]:  # Show top 4 metrics
                    metric_values = [metrics[symbol].get(metric, 0) for symbol in symbols]
                    
                    fig.add_trace(
                        go.Bar(
                            x=symbols,
                            y=metric_values,
                            name=metric.upper(),
                            opacity=0.8
                        ),
                        row=2, col=1
                    )
            
            # 4. Volatility Analysis (rolling std)
            for i, (symbol, data) in enumerate(stock_data.items()):
                volatility = data['close'].rolling(window=20).std()
                
                fig.add_trace(
                    go.Scatter(
                        x=data.index,
                        y=volatility,
                        mode='lines',
                        name=f'{symbol} Volatility',
                        line=dict(color=colors[i], width=2),
                        legendgroup=symbol,
                        showlegend=False
                    ),
                    row=2, col=2
                )
            
            # 5. Volume Comparison
            for i, (symbol, data) in enumerate(stock_data.items()):
                fig.add_trace(
                    go.Scatter(
                        x=data.index,
                        y=data['volume'],
                        mode='lines',
                        name=f'{symbol} Volume',
                        line=dict(color=colors[i], width=1),
                        legendgroup=symbol,
                        showlegend=False
                    ),
                    row=3, col=1
                )
            
            # 6. Returns Distribution
            for i, (symbol, data) in enumerate(stock_data.items()):
                returns = data['close'].pct_change().dropna()
                
                fig.add_trace(
                    go.Histogram(
                        x=returns,
                        name=f'{symbol} Returns',
                        opacity=0.7,
                        nbinsx=30,
                        legendgroup=symbol,
                        showlegend=False
                    ),
                    row=3, col=2
                )
            
            # Update layout
            fig.update_layout(
                title=title,
                height=1200,
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )
            
            # Update axes labels
            fig.update_xaxes(title_text="Date", row=1, col=1)
            fig.update_yaxes(title_text="Normalized Price", row=1, col=1)
            
            fig.update_xaxes(title_text="Actual Price", row=1, col=2)
            fig.update_yaxes(title_text="Predicted Price", row=1, col=2)
            
            fig.update_xaxes(title_text="Stock", row=2, col=1)
            fig.update_yaxes(title_text="Metric Value", row=2, col=1)
            
            fig.update_xaxes(title_text="Date", row=2, col=2)
            fig.update_yaxes(title_text="Volatility", row=2, col=2)
            
            fig.update_xaxes(title_text="Date", row=3, col=1)
            fig.update_yaxes(title_text="Volume", row=3, col=1)
            
            fig.update_xaxes(title_text="Returns", row=3, col=2)
            fig.update_yaxes(title_text="Frequency", row=3, col=2)
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create multi-stock dashboard: {e}")
            raise VisualizationError(f"Multi-stock dashboard creation failed: {e}")
    
    def create_model_performance_dashboard(self, 
                                         model_results: Dict[str, Dict[str, Any]],
                                         title: str = "Model Performance Dashboard") -> plt.Figure:
        """Create dashboard comparing different model performances.
        
        Args:
            model_results: Dictionary of model_name -> results dict
            title: Dashboard title
            
        Returns:
            Matplotlib figure
        """
        try:
            fig = plt.figure(figsize=(20, 12), dpi=self.dpi)
            
            # Create grid layout
            gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
            
            model_names = list(model_results.keys())
            colors = sns.color_palette(self.color_palette, len(model_names))
            
            # 1. Overall Performance Metrics (2x2 grid)
            ax1 = fig.add_subplot(gs[0, :2])\n            
            # Collect all metrics
            all_metrics = set()
            for results in model_results.values():
                if 'metrics' in results:
                    all_metrics.update(results['metrics'].keys())
            
            # Create grouped bar chart
            metric_list = list(all_metrics)[:6]  # Top 6 metrics
            x = np.arange(len(metric_list))
            width = 0.8 / len(model_names)
            
            for i, (model_name, results) in enumerate(model_results.items()):
                if 'metrics' in results:
                    values = [results['metrics'].get(metric, 0) for metric in metric_list]
                    ax1.bar(x + i * width, values, width, label=model_name, 
                           color=colors[i], alpha=0.8)
            
            ax1.set_xlabel('Metrics')
            ax1.set_ylabel('Score')
            ax1.set_title('Model Performance Comparison', fontweight='bold')
            ax1.set_xticks(x + width * (len(model_names) - 1) / 2)
            ax1.set_xticklabels(metric_list, rotation=45, ha='right')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Training Time Comparison
            ax2 = fig.add_subplot(gs[0, 2])
            
            training_times = []
            for model_name in model_names:
                results = model_results[model_name]
                training_time = results.get('training_time', 0)
                training_times.append(training_time)
            
            bars = ax2.bar(model_names, training_times, color=colors, alpha=0.8)
            ax2.set_ylabel('Training Time (seconds)')
            ax2.set_title('Training Time', fontweight='bold')
            ax2.tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, time_val in zip(bars, training_times):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + max(training_times) * 0.01,
                        f'{time_val:.1f}s', ha='center', va='bottom')
            
            # 3. Feature Importance Comparison
            ax3 = fig.add_subplot(gs[0, 3])
            
            # Get common top features across models
            all_features = set()
            for results in model_results.values():
                if 'feature_importance' in results:
                    all_features.update(results['feature_importance'].keys())
            
            if all_features:
                top_features = list(all_features)[:10]
                
                # Create heatmap data
                importance_matrix = []
                for model_name in model_names:
                    results = model_results[model_name]
                    if 'feature_importance' in results:
                        row = [results['feature_importance'].get(feat, 0) for feat in top_features]
                        importance_matrix.append(row)
                    else:
                        importance_matrix.append([0] * len(top_features))
                
                im = ax3.imshow(importance_matrix, cmap='YlOrRd', aspect='auto')
                ax3.set_xticks(range(len(top_features)))
                ax3.set_xticklabels([f[:8] + '...' if len(f) > 8 else f for f in top_features], 
                                   rotation=45, ha='right')
                ax3.set_yticks(range(len(model_names)))
                ax3.set_yticklabels(model_names)
                ax3.set_title('Feature Importance', fontweight='bold')
                
                # Add colorbar
                plt.colorbar(im, ax=ax3, shrink=0.8)
            
            # 4. Prediction Accuracy Over Time (if available)
            ax4 = fig.add_subplot(gs[1, :2])
            
            for i, (model_name, results) in enumerate(model_results.items()):
                if 'predictions' in results and 'actual' in results:
                    predictions = results['predictions']
                    actual = results['actual']
                    
                    # Calculate rolling accuracy
                    window_size = min(20, len(predictions) // 4)
                    if window_size > 1:
                        rolling_mse = []
                        for j in range(window_size, len(predictions)):
                            window_pred = predictions[j-window_size:j]
                            window_actual = actual[j-window_size:j]
                            mse = np.mean((window_pred - window_actual) ** 2)
                            rolling_mse.append(mse)
                        
                        ax4.plot(range(window_size, len(predictions)), rolling_mse, 
                                label=model_name, color=colors[i], linewidth=2)
            
            ax4.set_xlabel('Time Step')
            ax4.set_ylabel('Rolling MSE')
            ax4.set_title('Prediction Accuracy Over Time', fontweight='bold')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # 5. Residuals Analysis
            ax5 = fig.add_subplot(gs[1, 2:])
            
            for i, (model_name, results) in enumerate(model_results.items()):
                if 'predictions' in results and 'actual' in results:
                    predictions = results['predictions']
                    actual = results['actual']
                    residuals = actual - predictions
                    
                    ax5.hist(residuals, bins=20, alpha=0.6, label=model_name, 
                            color=colors[i], density=True)
            
            ax5.set_xlabel('Residuals')
            ax5.set_ylabel('Density')
            ax5.set_title('Residuals Distribution', fontweight='bold')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            
            # 6. Model Complexity vs Performance
            ax6 = fig.add_subplot(gs[2, :2])
            
            complexities = []
            performances = []
            
            for model_name, results in model_results.items():
                # Use number of features as complexity proxy
                complexity = len(results.get('feature_importance', {}))
                # Use R² as performance metric
                performance = results.get('metrics', {}).get('r2_score', 0)
                
                complexities.append(complexity)
                performances.append(performance)
            
            scatter = ax6.scatter(complexities, performances, c=colors, s=100, alpha=0.8)
            
            # Add model name labels
            for i, model_name in enumerate(model_names):
                ax6.annotate(model_name, (complexities[i], performances[i]), 
                           xytext=(5, 5), textcoords='offset points', fontsize=10)
            
            ax6.set_xlabel('Model Complexity (# Features)')
            ax6.set_ylabel('Performance (R²)')
            ax6.set_title('Complexity vs Performance', fontweight='bold')
            ax6.grid(True, alpha=0.3)
            
            # 7. Summary Statistics Table
            ax7 = fig.add_subplot(gs[2, 2:])
            ax7.axis('tight')
            ax7.axis('off')
            
            # Create summary table
            table_data = []
            for model_name, results in model_results.items():
                metrics = results.get('metrics', {})
                row = [
                    model_name,
                    f"{metrics.get('rmse', 0):.4f}",
                    f"{metrics.get('mae', 0):.4f}",
                    f"{metrics.get('r2_score', 0):.4f}",
                    f"{results.get('training_time', 0):.1f}s"
                ]
                table_data.append(row)
            
            table = ax7.table(cellText=table_data,
                             colLabels=['Model', 'RMSE', 'MAE', 'R²', 'Time'],
                             cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)
            ax7.set_title('Performance Summary', fontweight='bold')
            
            plt.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create model performance dashboard: {e}")
            raise VisualizationError(f"Model performance dashboard creation failed: {e}")
    
    def create_explanation_comparison_dashboard(self, 
                                              explanation_results: Dict[str, Dict[str, Any]],
                                              title: str = "Explanation Analysis Dashboard") -> plt.Figure:
        """Create dashboard for comparing explanation methods across stocks.
        
        Args:
            explanation_results: Dictionary of stock_symbol -> explanation results
            title: Dashboard title
            
        Returns:
            Matplotlib figure
        """
        try:
            fig = plt.figure(figsize=(18, 12), dpi=self.dpi)
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
            
            symbols = list(explanation_results.keys())
            colors = sns.color_palette(self.color_palette, len(symbols))
            
            # 1. Feature Importance Consistency Across Stocks
            ax1 = fig.add_subplot(gs[0, :])
            
            # Collect all features
            all_features = set()
            for results in explanation_results.values():
                if 'shap_importance' in results:
                    all_features.update(results['shap_importance'].keys())
            
            top_features = list(all_features)[:15]
            
            # Create heatmap
            importance_matrix = []
            for symbol in symbols:
                results = explanation_results[symbol]
                if 'shap_importance' in results:
                    row = [results['shap_importance'].get(feat, 0) for feat in top_features]
                    importance_matrix.append(row)
                else:
                    importance_matrix.append([0] * len(top_features))
            
            im1 = ax1.imshow(importance_matrix, cmap='RdYlBu_r', aspect='auto')
            ax1.set_xticks(range(len(top_features)))
            ax1.set_xticklabels([f[:12] + '...' if len(f) > 12 else f for f in top_features], 
                               rotation=45, ha='right')
            ax1.set_yticks(range(len(symbols)))
            ax1.set_yticklabels(symbols)
            ax1.set_title('SHAP Feature Importance Across Stocks', fontweight='bold')
            plt.colorbar(im1, ax=ax1, shrink=0.8)
            
            # 2. Explanation Method Correlation
            ax2 = fig.add_subplot(gs[1, 0])
            
            # Calculate correlation between SHAP and LIME for each stock
            correlations = []
            for symbol, results in explanation_results.items():
                if 'shap_importance' in results and 'lime_importance' in results:
                    shap_imp = results['shap_importance']
                    lime_imp = results['lime_importance']
                    
                    # Get common features
                    common_features = set(shap_imp.keys()) & set(lime_imp.keys())
                    if len(common_features) > 3:
                        shap_values = [shap_imp[f] for f in common_features]
                        lime_values = [abs(lime_imp[f]) for f in common_features]  # Use abs for LIME
                        
                        correlation = np.corrcoef(shap_values, lime_values)[0, 1]
                        correlations.append(correlation)
                    else:
                        correlations.append(0)
                else:
                    correlations.append(0)
            
            bars = ax2.bar(symbols, correlations, color=colors, alpha=0.8)
            ax2.set_ylabel('SHAP-LIME Correlation')
            ax2.set_title('Explanation Method Agreement', fontweight='bold')
            ax2.tick_params(axis='x', rotation=45)
            ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Good Agreement')
            ax2.legend()
            
            # Add value labels
            for bar, corr in zip(bars, correlations):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                        f'{corr:.2f}', ha='center', va='bottom')
            
            # 3. Top Features Frequency
            ax3 = fig.add_subplot(gs[1, 1])
            
            # Count how often each feature appears in top 5 for each stock
            feature_frequency = {}
            for results in explanation_results.values():
                if 'shap_importance' in results:
                    top_5_features = list(results['shap_importance'].keys())[:5]
                    for feature in top_5_features:
                        feature_frequency[feature] = feature_frequency.get(feature, 0) + 1
            
            # Plot top 10 most frequent features
            sorted_features = sorted(feature_frequency.items(), key=lambda x: x[1], reverse=True)[:10]
            features, frequencies = zip(*sorted_features)
            
            ax3.barh(range(len(features)), frequencies, color='#2E86AB', alpha=0.8)
            ax3.set_yticks(range(len(features)))
            ax3.set_yticklabels([f[:15] + '...' if len(f) > 15 else f for f in features])
            ax3.set_xlabel('Frequency in Top 5')
            ax3.set_title('Most Important Features', fontweight='bold')
            ax3.invert_yaxis()
            
            # 4. Explanation Stability Analysis
            ax4 = fig.add_subplot(gs[1, 2])
            
            # Calculate coefficient of variation for top features across stocks
            stability_scores = []
            for feature in top_features[:10]:
                feature_values = []
                for results in explanation_results.values():
                    if 'shap_importance' in results:
                        value = results['shap_importance'].get(feature, 0)
                        feature_values.append(abs(value))
                
                if len(feature_values) > 1 and np.mean(feature_values) > 0:
                    cv = np.std(feature_values) / np.mean(feature_values)
                    stability_scores.append(cv)
                else:
                    stability_scores.append(0)
            
            ax4.barh(range(len(top_features[:10])), stability_scores, 
                    color='#A23B72', alpha=0.8)
            ax4.set_yticks(range(len(top_features[:10])))
            ax4.set_yticklabels([f[:12] + '...' if len(f) > 12 else f for f in top_features[:10]])
            ax4.set_xlabel('Coefficient of Variation')
            ax4.set_title('Feature Stability', fontweight='bold')
            ax4.invert_yaxis()
            
            # 5. Explanation Quality Metrics
            ax5 = fig.add_subplot(gs[2, :])
            
            # Create summary statistics for each stock
            summary_data = []
            for symbol, results in explanation_results.items():
                row_data = [symbol]
                
                # Number of significant features (SHAP > threshold)
                if 'shap_importance' in results:
                    significant_features = sum(1 for v in results['shap_importance'].values() if abs(v) > 0.01)
                    row_data.append(significant_features)
                else:
                    row_data.append(0)
                
                # Explanation coverage (sum of absolute SHAP values)
                if 'shap_importance' in results:
                    coverage = sum(abs(v) for v in results['shap_importance'].values())
                    row_data.append(f"{coverage:.3f}")
                else:
                    row_data.append("0.000")
                
                # Top feature importance
                if 'shap_importance' in results and results['shap_importance']:
                    top_importance = max(abs(v) for v in results['shap_importance'].values())
                    row_data.append(f"{top_importance:.3f}")
                else:
                    row_data.append("0.000")
                
                # LIME-SHAP correlation
                if len(correlations) > len(summary_data):
                    row_data.append(f"{correlations[len(summary_data)]:.3f}")
                else:
                    row_data.append("0.000")
                
                summary_data.append(row_data)
            
            # Create table
            ax5.axis('tight')
            ax5.axis('off')
            
            table = ax5.table(cellText=summary_data,
                             colLabels=['Stock', '# Significant Features', 'Coverage', 'Top Importance', 'SHAP-LIME Corr'],
                             cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.8)
            ax5.set_title('Explanation Quality Summary', fontweight='bold', pad=20)
            
            plt.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create explanation comparison dashboard: {e}")
            raise VisualizationError(f"Explanation comparison dashboard creation failed: {e}")
    
    def export_dashboard(self, figure, filename: str, format: str = 'html') -> None:
        """Export dashboard to file.
        
        Args:
            figure: Plotly or matplotlib figure
            filename: Output filename
            format: Export format ('html', 'png', 'pdf')
        """
        try:
            output_path = Path(filename)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if hasattr(figure, 'write_html'):  # Plotly figure
                if format == 'html':
                    figure.write_html(filename)
                elif format == 'png':
                    figure.write_image(filename, format='png', width=1920, height=1080)
                elif format == 'pdf':
                    figure.write_image(filename, format='pdf', width=1920, height=1080)
            else:  # Matplotlib figure
                figure.savefig(filename, format=format, dpi=self.dpi, 
                              bbox_inches='tight', facecolor='white')
            
            logger.info(f"Dashboard exported to {filename}")
            
        except Exception as e:
            logger.error(f"Failed to export dashboard: {e}")
            raise VisualizationError(f"Dashboard export failed: {e}")