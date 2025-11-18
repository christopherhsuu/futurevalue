"""
Baseball Career Trajectory Prediction Model
Complete pipeline from data loading to projection generation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import silhouette_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import euclidean
import warnings
warnings.filterwarnings('ignore')

# Note: fastdtw removed - using simpler similarity metrics instead

# ============================================================================
# STEP 1: DATA LOADING AND ENRICHMENT
# ============================================================================

class CareerTrajectoryModel:
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.career_features = None
        self.clusters = None
        self.cluster_model = None
        self.classifier = None
        self.scaler = StandardScaler()
        
    def load_and_enrich_data(self, actual_career_years=None):
        """Load data and add essential features
        
        Parameters:
        -----------
        actual_career_years : dict, optional
            Dictionary mapping player_id to their actual MLB debut year
            e.g., {'pujols01': 2001, 'soto01': 2018}
            If not provided, will estimate from first appearance in dataset
        """
        print("Loading and enriching data...")
        
        # Sort by player and year
        self.df = self.df.sort_values(['player_id', 'year'])
        
        # Add career year number for each player
        if actual_career_years is not None:
            # Use actual debut years if provided
            self.df['career_year'] = self.df.apply(
                lambda row: row['year'] - actual_career_years.get(row['player_id'], 
                                                                   row['year']) + 1,
                axis=1
            )
        else:
            # Estimate from first appearance in dataset (will be wrong for veterans!)
            self.df['career_year'] = self.df.groupby('player_id').cumcount() + 1
            
            # Filter out players who clearly started their career before the dataset
            # Heuristic: if first season has high PA and good stats, probably a veteran
            first_seasons = self.df[self.df['career_year'] == 1].copy()
            veteran_indicators = (
                (first_seasons['pa'] > 500) & 
                (first_seasons['woba'] > 0.320) &
                (self.df['year'].min() - first_seasons['year'] == 0)  # First year of dataset
            )
            likely_veterans = first_seasons[veteran_indicators]['player_id'].unique()
            
            print(f"WARNING: Detected {len(likely_veterans)} likely veterans in dataset")
            print("These players' early career data may be inaccurate.")
            print("Consider providing actual_career_years parameter or filtering them out.")
        
        # Calculate player age (you'll need to add birth year data)
        # For now, estimate based on typical debut age
        # TODO: Merge with birth year data if available
        self.df['estimated_age'] = self.df['year'] - self.df.groupby('player_id')['year'].transform('min') + 23
        
        # Fill missing values for key stats
        key_stats = ['woba', 'xwoba', 'k_percent', 'bb_percent', 'iso', 'babip', 
                     'hardhit_percent', 'barrels_per_pa_percent', 'launch_speed']
        
        for stat in key_stats:
            if stat in self.df.columns:
                # Fill with league average for that year
                self.df[stat] = self.df.groupby('year')[stat].transform(
                    lambda x: x.fillna(x.median())
                )
        
        # Calculate luck indicators
        self.df['woba_luck'] = self.df['woba'] - self.df['xwoba']
        self.df['ba_luck'] = self.df['ba'] - self.df['xba']
        
        # Era-adjusted stats (normalize to league average = 100)
        for stat in ['woba', 'iso', 'k_percent', 'bb_percent']:
            if stat in self.df.columns:
                league_avg = self.df.groupby('year')[stat].transform('mean')
                self.df[f'{stat}_plus'] = (self.df[stat] / league_avg) * 100
        
        print(f"Loaded {len(self.df)} player-seasons")
        print(f"Unique players: {self.df['player_id'].nunique()}")
        
        return self.df
    
    def filter_to_true_rookies(self, min_year=2018):
        """
        Filter dataset to only include players who debuted during the dataset timeframe
        This removes veterans whose early career we don't have data for
        
        Parameters:
        -----------
        min_year : int
            Only keep players who first appeared in this year or later
        """
        print(f"\nFiltering to players who debuted in {min_year} or later...")
        
        # Get first year for each player
        first_years = self.df.groupby('player_id')['year'].min()
        
        # Keep only players who debuted in min_year or later
        true_rookies = first_years[first_years >= min_year].index
        
        original_count = self.df['player_id'].nunique()
        self.df = self.df[self.df['player_id'].isin(true_rookies)]
        new_count = self.df['player_id'].nunique()
        
        print(f"Removed {original_count - new_count} veterans")
        print(f"Kept {new_count} players with complete early career data")
        print(f"Remaining player-seasons: {len(self.df)}")
        
        return self.df

# ============================================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================================

    def create_trajectory_features(self):
        """Create year-over-year change features"""
        print("Creating trajectory features...")
        
        # Sort to ensure proper ordering
        self.df = self.df.sort_values(['player_id', 'year'])
        
        # Calculate year-over-year changes
        change_stats = ['woba', 'xwoba', 'k_percent', 'bb_percent', 'iso', 
                       'hardhit_percent', 'barrels_per_pa_percent']
        
        for stat in change_stats:
            if stat in self.df.columns:
                # YoY change
                self.df[f'{stat}_yoy_change'] = self.df.groupby('player_id')[stat].diff()
                
                # YoY percent change
                self.df[f'{stat}_yoy_pct_change'] = self.df.groupby('player_id')[stat].pct_change()
        
        # Calculate rolling averages (2-year and 3-year)
        for stat in ['woba', 'k_percent', 'iso']:
            if stat in self.df.columns:
                self.df[f'{stat}_2yr_avg'] = self.df.groupby('player_id')[stat].transform(
                    lambda x: x.rolling(2, min_periods=1).mean()
                )
                self.df[f'{stat}_3yr_avg'] = self.df.groupby('player_id')[stat].transform(
                    lambda x: x.rolling(3, min_periods=1).mean()
                )
        
        print("Trajectory features created")
        return self.df

# ============================================================================
# STEP 3: CREATE CAREER SUMMARIES FOR CLUSTERING
# ============================================================================

    def create_career_summaries(self, min_seasons=5):
        """Create summary statistics for each player's complete career"""
        print(f"Creating career summaries (minimum {min_seasons} seasons)...")
        
        # Filter to players with enough seasons
        career_lengths = self.df.groupby('player_id').size()
        qualified_players = career_lengths[career_lengths >= min_seasons].index
        
        qualified_df = self.df[self.df['player_id'].isin(qualified_players)]
        
        career_summaries = []
        
        for player_id in qualified_players:
            player_data = qualified_df[qualified_df['player_id'] == player_id].sort_values('year')
            
            # Early career (years 1-3)
            early_career = player_data[player_data['career_year'] <= 3]
            
            # Peak years (years 3-7)
            peak_career = player_data[(player_data['career_year'] >= 3) & 
                                     (player_data['career_year'] <= 7)]
            
            # Later career (year 5+)
            late_career = player_data[player_data['career_year'] >= 5]
            
            summary = {
                'player_id': player_id,
                'player_name': player_data['player_name'].iloc[0],
                'career_length': len(player_data),
                
                # Early career metrics (years 1-3)
                'early_woba': early_career['woba'].mean(),
                'early_xwoba': early_career['xwoba'].mean(),
                'early_k_pct': early_career['k_percent'].mean(),
                'early_bb_pct': early_career['bb_percent'].mean(),
                'early_iso': early_career['iso'].mean(),
                'early_hardhit': early_career['hardhit_percent'].mean(),
                'early_barrel_rate': early_career['barrels_per_pa_percent'].mean(),
                
                # Improvement trajectory
                'woba_yr1': player_data[player_data['career_year'] == 1]['woba'].iloc[0] if len(player_data) >= 1 else np.nan,
                'woba_yr2': player_data[player_data['career_year'] == 2]['woba'].iloc[0] if len(player_data) >= 2 else np.nan,
                'woba_yr3': player_data[player_data['career_year'] == 3]['woba'].iloc[0] if len(player_data) >= 3 else np.nan,
                'early_improvement': (early_career['woba'].iloc[-1] - early_career['woba'].iloc[0]) if len(early_career) >= 2 else 0,
                
                # Peak performance
                'peak_woba': peak_career['woba'].max() if len(peak_career) > 0 else early_career['woba'].max(),
                'peak_year': player_data['woba'].idxmax() if len(player_data) > 0 else np.nan,
                'peak_career_year': player_data.loc[player_data['woba'].idxmax(), 'career_year'] if len(player_data) > 0 else np.nan,
                
                # Prime characteristics
                'years_above_320_woba': (player_data['woba'] > 0.320).sum(),
                'years_above_350_woba': (player_data['woba'] > 0.350).sum(),
                'prime_length': (player_data['woba'] > player_data['woba'].mean()).sum(),
                
                # Decline patterns
                'decline_rate': late_career['woba'].diff().mean() if len(late_career) >= 2 else 0,
                'late_k_pct': late_career['k_percent'].mean() if len(late_career) > 0 else early_career['k_percent'].mean(),
                'k_rate_change': (late_career['k_percent'].mean() - early_career['k_percent'].mean()) if len(late_career) > 0 else 0,
                
                # Consistency
                'woba_volatility': player_data['woba'].std(),
                'woba_consistency': 1 / (player_data['woba'].std() + 0.01),  # Higher = more consistent
                
                # Power progression
                'iso_trend': (late_career['iso'].mean() - early_career['iso'].mean()) if len(late_career) > 0 else 0,
                
                # Plate discipline
                'bb_k_ratio_early': early_career['bb_percent'].mean() / (early_career['k_percent'].mean() + 1),
                'bb_k_ratio_career': player_data['bb_percent'].mean() / (player_data['k_percent'].mean() + 1),
                
                # Average age
                'avg_age_early': early_career['estimated_age'].mean(),
                
                # Playing time
                'total_pa': player_data['pa'].sum(),
                'avg_pa_per_season': player_data['pa'].mean(),
            }
            
            career_summaries.append(summary)
        
        self.career_features = pd.DataFrame(career_summaries)
        
        # Fill any remaining NaN values (only for numeric columns)
        numeric_columns = self.career_features.select_dtypes(include=[np.number]).columns
        self.career_features[numeric_columns] = self.career_features[numeric_columns].fillna(
            self.career_features[numeric_columns].median()
        )
        
        print(f"Created summaries for {len(self.career_features)} players")
        return self.career_features

# ============================================================================
# STEP 4: CLUSTER COMPLETE CAREERS
# ============================================================================

    def cluster_careers(self, n_clusters=10, method='kmeans'):
        """Cluster players by career trajectory"""
        print(f"Clustering careers into {n_clusters} groups...")
        
        # Select features for clustering
        cluster_features = [
            'early_woba', 'early_xwoba', 'early_k_pct', 'early_iso', 
            'early_hardhit', 'early_barrel_rate',
            'early_improvement', 'peak_woba', 'peak_career_year',
            'years_above_320_woba', 'years_above_350_woba', 'prime_length',
            'decline_rate', 'k_rate_change', 'woba_volatility',
            'iso_trend', 'bb_k_ratio_early', 'career_length'
        ]
        
        # Filter to features that exist
        cluster_features = [f for f in cluster_features if f in self.career_features.columns]
        
        X = self.career_features[cluster_features].fillna(0)
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Cluster
        if method == 'kmeans':
            self.cluster_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
        elif method == 'hierarchical':
            self.cluster_model = AgglomerativeClustering(n_clusters=n_clusters)
        
        self.career_features['cluster'] = self.cluster_model.fit_predict(X_scaled)
        
        # Calculate silhouette score
        silhouette = silhouette_score(X_scaled, self.career_features['cluster'])
        print(f"Silhouette Score: {silhouette:.3f}")
        
        # Analyze clusters
        self._analyze_clusters()
        
        return self.career_features

    def _analyze_clusters(self):
        """Analyze and name clusters based on characteristics"""
        print("\n" + "="*80)
        print("CLUSTER ANALYSIS")
        print("="*80)
        
        cluster_profiles = []
        
        for cluster_id in sorted(self.career_features['cluster'].unique()):
            cluster_data = self.career_features[self.career_features['cluster'] == cluster_id]
            
            profile = {
                'cluster_id': cluster_id,
                'count': len(cluster_data),
                'avg_early_woba': cluster_data['early_woba'].mean(),
                'avg_peak_woba': cluster_data['peak_woba'].mean(),
                'avg_career_length': cluster_data['career_length'].mean(),
                'avg_prime_length': cluster_data['prime_length'].mean(),
                'avg_decline_rate': cluster_data['decline_rate'].mean(),
                'pct_above_350': (cluster_data['years_above_350_woba'] > 0).mean() * 100,
            }
            
            # Assign cluster name based on characteristics
            if profile['avg_peak_woba'] > 0.380 and profile['avg_early_woba'] > 0.340:
                profile['name'] = "Superstar"
            elif profile['avg_peak_woba'] > 0.360 and profile['avg_early_woba'] < 0.320:
                profile['name'] = "Late Bloomer"
            elif profile['avg_early_woba'] > 0.340 and profile['avg_decline_rate'] < -0.015:
                profile['name'] = "Fast Burner"
            elif profile['avg_peak_woba'] > 0.340 and profile['avg_prime_length'] > 5:
                profile['name'] = "Consistent Star"
            elif profile['avg_career_length'] < 6 and profile['avg_early_woba'] < 0.300:
                profile['name'] = "Early Bust"
            elif profile['avg_peak_woba'] > 0.320 and profile['avg_career_length'] > 8:
                profile['name'] = "Solid Regular"
            else:
                profile['name'] = "Role Player"
            
            cluster_profiles.append(profile)
            
            # Print cluster summary
            print(f"\nCluster {cluster_id}: {profile['name']} (n={profile['count']})")
            print(f"  Early wOBA: {profile['avg_early_woba']:.3f}")
            print(f"  Peak wOBA: {profile['avg_peak_woba']:.3f}")
            print(f"  Career Length: {profile['avg_career_length']:.1f} seasons")
            print(f"  Prime Length: {profile['avg_prime_length']:.1f} seasons")
            print(f"  % with elite season: {profile['pct_above_350']:.1f}%")
            
            # Show example players
            top_players = cluster_data.nlargest(3, 'peak_woba')
            print(f"  Example players: {', '.join(top_players['player_name'].values)}")
        
        self.cluster_profiles = pd.DataFrame(cluster_profiles)
        return self.cluster_profiles

# ============================================================================
# STEP 5: TRAIN CLASSIFIER (EARLY CAREER → CLUSTER)
# ============================================================================

    def train_classifier(self):
        """Train model to predict cluster from early career performance"""
        print("\nTraining early-career classifier...")
        
        # Features from first 3 years only
        early_features = [
            'early_woba', 'early_xwoba', 'early_k_pct', 'early_bb_pct',
            'early_iso', 'early_hardhit', 'early_barrel_rate',
            'woba_yr1', 'woba_yr2', 'woba_yr3',
            'early_improvement', 'bb_k_ratio_early', 'avg_age_early'
        ]
        
        early_features = [f for f in early_features if f in self.career_features.columns]
        
        X = self.career_features[early_features].fillna(self.career_features[early_features].median())
        y = self.career_features['cluster']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train classifier
        self.classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            random_state=42
        )
        
        self.classifier.fit(X_train, y_train)
        
        # Evaluate
        train_score = self.classifier.score(X_train, y_train)
        test_score = self.classifier.score(X_test, y_test)
        
        print(f"Training Accuracy: {train_score:.3f}")
        print(f"Test Accuracy: {test_score:.3f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': early_features,
            'importance': self.classifier.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 5 Most Important Features:")
        print(feature_importance.head())
        
        return self.classifier

# ============================================================================
# STEP 6: PROJECTION GENERATION
# ============================================================================

    def project_player_career(self, player_name=None, player_id=None, 
                             current_seasons=None, verbose=True, 
                             use_all_seasons=True):
        """
        Project future career trajectory for any player at any point
        
        Parameters:
        -----------
        player_name : str, optional
            Name of player to project
        player_id : str, optional
            ID of player to project
        current_seasons : DataFrame, optional
            Manual data for player's seasons
        use_all_seasons : bool, default True
            If True, use ALL available seasons for projection (not just first 3)
            This allows projecting players at any career stage
        """
        
        if current_seasons is not None:
            # Use provided data
            player_data = current_seasons
        elif player_id is not None:
            player_data = self.df[self.df['player_id'] == player_id]
        elif player_name is not None:
            player_data = self.df[self.df['player_name'].str.contains(player_name, case=False)]
        else:
            raise ValueError("Must provide player_name, player_id, or current_seasons")
        
        if len(player_data) == 0:
            print(f"No data found for player")
            return None
        
        player_data = player_data.sort_values('career_year')
        
        # Use ALL available data or just early career
        if use_all_seasons:
            analysis_data = player_data.copy()
            seasons_completed = len(player_data)
        else:
            # Original behavior - only use first 3 seasons
            analysis_data = player_data[player_data['career_year'] <= 3].copy()
            seasons_completed = min(3, len(player_data))
        
        if len(analysis_data) == 0:
            print("Not enough data to make projection")
            return None
        
        # Create feature vector from available data
        features = {
            'early_woba': analysis_data['woba'].mean(),
            'early_xwoba': analysis_data['xwoba'].mean(),
            'early_k_pct': analysis_data['k_percent'].mean(),
            'early_bb_pct': analysis_data['bb_percent'].mean(),
            'early_iso': analysis_data['iso'].mean(),
            'early_hardhit': analysis_data['hardhit_percent'].mean(),
            'early_barrel_rate': analysis_data['barrels_per_pa_percent'].mean(),
            'woba_yr1': analysis_data[analysis_data['career_year'] == 1]['woba'].iloc[0] if len(analysis_data[analysis_data['career_year'] == 1]) > 0 else analysis_data['woba'].iloc[0],
            'woba_yr2': analysis_data[analysis_data['career_year'] == 2]['woba'].iloc[0] if len(analysis_data[analysis_data['career_year'] == 2]) > 0 else analysis_data['woba'].mean(),
            'woba_yr3': analysis_data[analysis_data['career_year'] == 3]['woba'].iloc[0] if len(analysis_data[analysis_data['career_year'] == 3]) > 0 else analysis_data['woba'].mean(),
            'early_improvement': analysis_data['woba'].iloc[-1] - analysis_data['woba'].iloc[0] if len(analysis_data) >= 2 else 0,
            'bb_k_ratio_early': analysis_data['bb_percent'].mean() / (analysis_data['k_percent'].mean() + 1),
            'avg_age_early': analysis_data['estimated_age'].mean(),
        }
        
        # Store additional context (not for classifier, just for display)
        context = {}
        if use_all_seasons and len(analysis_data) >= 2:
            recent_seasons = analysis_data.tail(2)
            context['recent_woba'] = recent_seasons['woba'].mean()
            context['recent_trend'] = analysis_data['woba'].iloc[-1] - analysis_data['woba'].iloc[-2] if len(analysis_data) >= 2 else 0
            context['current_age'] = analysis_data['estimated_age'].iloc[-1]
        
        feature_df = pd.DataFrame([features])
        feature_df = feature_df.fillna(feature_df.median())
        
        # Predict cluster probabilities
        cluster_probs = self.classifier.predict_proba(feature_df)[0]
        predicted_cluster = self.classifier.predict(feature_df)[0]
        
        if verbose:
            print("\n" + "="*80)
            print(f"PROJECTION FOR: {player_data['player_name'].iloc[0]}")
            print("="*80)
            
            latest_season = player_data.iloc[-1]
            print(f"\nCareer Status: {seasons_completed} seasons completed")
            print(f"Latest Season: {int(latest_season['year'])} (Career Year {int(latest_season['career_year'])})")
            print(f"Current Age: ~{int(latest_season['estimated_age'])}")
            
            print(f"\nRecent Performance (last {min(seasons_completed, 3)} seasons):")
            recent_avg = analysis_data.tail(3)
            print(f"  wOBA: {recent_avg['woba'].mean():.3f}")
            print(f"  xwOBA: {recent_avg['xwoba'].mean():.3f}")
            print(f"  AVG: {recent_avg['ba'].mean():.3f}")
            print(f"  OBP: {recent_avg['obp'].mean():.3f}")
            print(f"  SLG: {recent_avg['slg'].mean():.3f}")
            print(f"  ISO: {recent_avg['iso'].mean():.3f}")
            print(f"  K%: {recent_avg['k_percent'].mean():.1f}%")
            print(f"  BB%: {recent_avg['bb_percent'].mean():.1f}%")
            print(f"  HardHit%: {recent_avg['hardhit_percent'].mean():.1f}%")
            print(f"  Barrel%: {recent_avg['barrels_per_pa_percent'].mean():.1f}%")
            
            print(f"\nProjected Trajectory: {self.cluster_profiles[self.cluster_profiles['cluster_id'] == predicted_cluster]['name'].iloc[0]}")
            print(f"Confidence: {cluster_probs[predicted_cluster]:.1%}")
            
            print("\nCluster Probabilities:")
            for i, prob in enumerate(cluster_probs):
                if prob > 0.05:  # Only show significant probabilities
                    cluster_name = self.cluster_profiles[self.cluster_profiles['cluster_id'] == i]['name'].iloc[0]
                    print(f"  {cluster_name}: {prob:.1%}")
        
        # Generate year-by-year projections
        projections = self._generate_projections(predicted_cluster, cluster_probs, 
                                                 features, seasons_completed)
        
        if verbose and len(projections) > 0:
            print("\n" + "="*80)
            print("PROJECTED FUTURE SEASONS")
            print("="*80)
            
            # Display core stats in a nice format
            display_cols = ['career_year', 'pa', 'ba', 'obp', 'slg', 'woba', 
                          'iso', 'k_percent', 'bb_percent', 'hrs']
            
            # Only show columns that exist
            display_cols = [col for col in display_cols if col in projections.columns]
            
            print("\nCore Offensive Stats:")
            print(projections[display_cols].to_string(index=False))
            
            # Show quality of contact if available
            contact_cols = ['career_year', 'hardhit_percent', 'barrels_per_pa_percent', 
                          'launch_speed', 'launch_angle']
            contact_cols = [col for col in contact_cols if col in projections.columns]
            
            if len(contact_cols) > 1:
                print("\nQuality of Contact:")
                print(projections[contact_cols].to_string(index=False))
            
            # Show counting stats if available
            counting_cols = ['career_year', 'hrs', 'singles', 'doubles', 'triples']
            counting_cols = [col for col in counting_cols if col in projections.columns]
            
            if len(counting_cols) > 1:
                print("\nProjected Hit Distribution:")
                print(projections[counting_cols].to_string(index=False))
        
        return {
            'player_name': player_data['player_name'].iloc[0],
            'seasons_completed': seasons_completed,
            'current_stats': features,
            'predicted_cluster': predicted_cluster,
            'cluster_probabilities': cluster_probs,
            'projections': projections
        }

    def _generate_projections(self, predicted_cluster, cluster_probs, 
                             current_features, seasons_completed):
        """Generate year-by-year statistical projections for all key stats"""
        
        # Get typical trajectory for this cluster
        cluster_players = self.career_features[
            self.career_features['cluster'] == predicted_cluster
        ]
        
        # Stats to project
        stats_to_project = [
            'woba', 'xwoba', 'ba', 'obp', 'slg', 'iso', 'babip',
            'k_percent', 'bb_percent', 'hrs', 'singles', 'doubles', 'triples',
            'hardhit_percent', 'barrels_per_pa_percent', 'launch_speed', 
            'launch_angle', 'pa', 'abs'
        ]
        
        # Calculate average trajectory
        max_years = 15
        projections = []
        
        for year in range(seasons_completed + 1, max_years + 1):
            # Get historical data for this career year from cluster
            year_data = self.df[
                (self.df['player_id'].isin(cluster_players['player_id'])) &
                (self.df['career_year'] == year)
            ]
            
            if len(year_data) < 3:  # Not enough data
                break
            
            # Initialize projection dict
            year_projection = {'career_year': year}
            
            # Weighted projection based on cluster probabilities for each stat
            for stat in stats_to_project:
                if stat not in self.df.columns:
                    continue
                
                weighted_proj = 0
                total_weight = 0
                
                for cluster_id, prob in enumerate(cluster_probs):
                    if prob < 0.05:
                        continue
                        
                    cluster_year_data = self.df[
                        (self.df['player_id'].isin(
                            self.career_features[self.career_features['cluster'] == cluster_id]['player_id']
                        )) &
                        (self.df['career_year'] == year)
                    ]
                    
                    if len(cluster_year_data) > 0 and not cluster_year_data[stat].isna().all():
                        weighted_proj += prob * cluster_year_data[stat].median()
                        total_weight += prob
                
                # Normalize by total weight
                if total_weight > 0:
                    weighted_proj /= total_weight
                else:
                    weighted_proj = year_data[stat].median() if len(year_data) > 0 else 0
                
                # Apply regression to the mean for rate stats (not counting stats)
                if stat in ['woba', 'xwoba', 'ba', 'obp', 'slg', 'iso', 'babip', 
                           'k_percent', 'bb_percent', 'hardhit_percent', 
                           'barrels_per_pa_percent']:
                    regression_factor = min(0.3, (year - seasons_completed) * 0.05)
                    
                    # League averages for key stats
                    league_averages = {
                        'woba': 0.315, 'xwoba': 0.315, 'ba': 0.245, 'obp': 0.315,
                        'slg': 0.400, 'iso': 0.155, 'babip': 0.295, 
                        'k_percent': 23.0, 'bb_percent': 8.5,
                        'hardhit_percent': 37.0, 'barrels_per_pa_percent': 6.5,
                    }
                    
                    league_avg = league_averages.get(stat, weighted_proj)
                    weighted_proj = weighted_proj * (1 - regression_factor) + league_avg * regression_factor
                
                # Round appropriately based on stat type
                if stat in ['pa', 'abs', 'hrs', 'singles', 'doubles', 'triples']:
                    year_projection[stat] = int(round(weighted_proj, 0))
                elif stat in ['k_percent', 'bb_percent', 'hardhit_percent', 
                             'barrels_per_pa_percent', 'launch_angle']:
                    year_projection[stat] = round(weighted_proj, 1)
                elif stat in ['launch_speed']:
                    year_projection[stat] = round(weighted_proj, 1)
                else:
                    year_projection[stat] = round(weighted_proj, 3)
            
            projections.append(year_projection)
        
        proj_df = pd.DataFrame(projections)
        
        # Ensure consistency between stats (e.g., OBP >= BA, SLG >= ISO + BA)
        if 'obp' in proj_df.columns and 'ba' in proj_df.columns:
            proj_df['obp'] = proj_df[['obp', 'ba']].max(axis=1)
        
        if 'slg' in proj_df.columns and 'iso' in proj_df.columns and 'ba' in proj_df.columns:
            # SLG should be at least BA + ISO
            min_slg = proj_df['ba'] + proj_df['iso']
            proj_df['slg'] = proj_df['slg'].where(proj_df['slg'] >= min_slg, min_slg)
        
        return proj_df

# ============================================================================
# STEP 7: BACKTESTING
# ============================================================================

    def backtest_model(self, test_year=2020, seasons_to_use=3):
        """
        Backtest model by projecting players as of test_year 
        and comparing to actual results
        """
        print(f"\nBacktesting model using data through {test_year}...")
        
        # Get players who had 3+ seasons by test_year
        early_data = self.df[self.df['year'] <= test_year]
        player_season_counts = early_data.groupby('player_id').size()
        test_players = player_season_counts[player_season_counts >= seasons_to_use].index
        
        # Get actual future performance (2021-2023)
        actual_future = self.df[
            (self.df['year'] > test_year) & 
            (self.df['player_id'].isin(test_players))
        ]
        
        results = []
        
        for player_id in test_players[:50]:  # Test on subset for speed
            # Get player's early career data
            player_early = early_data[early_data['player_id'] == player_id]
            
            if len(player_early) < seasons_to_use:
                continue
            
            # Make projection
            try:
                projection = self.project_player_career(
                    player_id=player_id,
                    verbose=False
                )
                
                if projection is None:
                    continue
                
                # Get actual performance
                player_actual = actual_future[actual_future['player_id'] == player_id]
                
                if len(player_actual) == 0:
                    continue
                
                # Compare
                actual_woba = player_actual['woba'].mean()
                projected_woba = projection['projections']['woba'].mean()
                
                results.append({
                    'player_id': player_id,
                    'player_name': player_early['player_name'].iloc[0],
                    'actual_woba': actual_woba,
                    'projected_woba': projected_woba,
                    'error': abs(actual_woba - projected_woba)
                })
            except Exception as e:
                continue
        
        results_df = pd.DataFrame(results)
        
        if len(results_df) > 0:
            mae = results_df['error'].mean()
            print(f"\nBacktest Results (n={len(results_df)} players):")
            print(f"Mean Absolute Error: {mae:.3f} wOBA")
            print(f"Median Error: {results_df['error'].median():.3f} wOBA")
            
            print("\nBest Projections:")
            print(results_df.nsmallest(5, 'error')[['player_name', 'actual_woba', 'projected_woba', 'error']])
            
            print("\nWorst Projections:")
            print(results_df.nlargest(5, 'error')[['player_name', 'actual_woba', 'projected_woba', 'error']])
        
        return results_df

# ============================================================================
# STEP 8: VISUALIZATION
# ============================================================================

    def visualize_clusters(self, save_path=None):
        """Visualize career clusters"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Early vs Peak Performance
        ax1 = axes[0, 0]
        for cluster_id in self.career_features['cluster'].unique():
            cluster_data = self.career_features[self.career_features['cluster'] == cluster_id]
            cluster_name = self.cluster_profiles[self.cluster_profiles['cluster_id'] == cluster_id]['name'].iloc[0]
            ax1.scatter(cluster_data['early_woba'], cluster_data['peak_woba'], 
                       label=cluster_name, alpha=0.6, s=50)
        ax1.set_xlabel('Early Career wOBA (Years 1-3)')
        ax1.set_ylabel('Peak wOBA')
        ax1.set_title('Early Performance vs Peak Performance by Cluster')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Career Length Distribution
        ax2 = axes[0, 1]
        self.career_features.boxplot(column='career_length', by='cluster', ax=ax2)
        ax2.set_xlabel('Cluster')
        ax2.set_ylabel('Career Length (seasons)')
        ax2.set_title('Career Length by Cluster')
        plt.sca(ax2)
        plt.xticks(rotation=45)
        
        # Plot 3: Decline Rate
        ax3 = axes[1, 0]
        self.career_features.boxplot(column='decline_rate', by='cluster', ax=ax3)
        ax3.set_xlabel('Cluster')
        ax3.set_ylabel('Decline Rate (wOBA per year)')
        ax3.set_title('Performance Decline Rate by Cluster')
        plt.sca(ax3)
        plt.xticks(rotation=45)
        
        # Plot 4: Cluster Sizes
        ax4 = axes[1, 1]
        cluster_counts = self.career_features['cluster'].value_counts().sort_index()
        cluster_names = [self.cluster_profiles[self.cluster_profiles['cluster_id'] == i]['name'].iloc[0] 
                        for i in cluster_counts.index]
        ax4.bar(range(len(cluster_counts)), cluster_counts.values)
        ax4.set_xticks(range(len(cluster_counts)))
        ax4.set_xticklabels(cluster_names, rotation=45, ha='right')
        ax4.set_xlabel('Cluster Type')
        ax4.set_ylabel('Number of Players')
        ax4.set_title('Distribution of Players Across Clusters')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

    def plot_player_trajectory(self, player_name=None, player_id=None):
        """Plot actual career trajectory for a specific player"""
        if player_id:
            player_data = self.df[self.df['player_id'] == player_id]
        elif player_name:
            player_data = self.df[self.df['player_name'].str.contains(player_name, case=False)]
        else:
            return
        
        if len(player_data) == 0:
            print("Player not found")
            return
        
        player_data = player_data.sort_values('year')
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # wOBA trajectory
        ax1 = axes[0, 0]
        ax1.plot(player_data['career_year'], player_data['woba'], marker='o', linewidth=2, markersize=8)
        ax1.axhline(y=0.320, color='gray', linestyle='--', alpha=0.5, label='League Average')
        ax1.set_xlabel('Career Year')
        ax1.set_ylabel('wOBA')
        ax1.set_title(f"{player_data['player_name'].iloc[0]} - wOBA Trajectory")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # K% trajectory
        ax2 = axes[0, 1]
        ax2.plot(player_data['career_year'], player_data['k_percent'], 
                marker='o', color='red', linewidth=2, markersize=8)
        ax2.set_xlabel('Career Year')
        ax2.set_ylabel('K%')
        ax2.set_title('Strikeout Rate Trajectory')
        ax2.grid(True, alpha=0.3)
        
        # ISO trajectory
        ax3 = axes[1, 0]
        ax3.plot(player_data['career_year'], player_data['iso'], 
                marker='o', color='green', linewidth=2, markersize=8)
        ax3.set_xlabel('Career Year')
        ax3.set_ylabel('ISO')
        ax3.set_title('Power (ISO) Trajectory')
        ax3.grid(True, alpha=0.3)
        
        # Barrel Rate trajectory
        ax4 = axes[1, 1]
        ax4.plot(player_data['career_year'], player_data['barrels_per_pa_percent'], 
                marker='o', color='purple', linewidth=2, markersize=8)
        ax4.set_xlabel('Career Year')
        ax4.set_ylabel('Barrel%')
        ax4.set_title('Barrel Rate Trajectory')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# ============================================================================
# MAIN EXECUTION PIPELINE
# ============================================================================

def main():
    """
    Complete pipeline execution
    """
    
    # Initialize model
    print("Initializing Career Trajectory Model...")
    model = CareerTrajectoryModel('15-25playerseasons.csv')
    
    # Step 1: Load and enrich data
    df = model.load_and_enrich_data()
    
    # Step 2: Create trajectory features
    df = model.create_trajectory_features()
    
    # Step 3: Create career summaries
    career_summaries = model.create_career_summaries(min_seasons=5)
    
    # Step 4: Cluster careers
    clustered_careers = model.cluster_careers(n_clusters=8, method='kmeans')
    
    # Step 5: Train classifier
    classifier = model.train_classifier()
    
    # Step 6: Visualize results
    model.visualize_clusters(save_path='cluster_analysis.png')
    
    # Step 7: Make projections for specific players
    print("\n" + "="*80)
    print("EXAMPLE PROJECTIONS")
    print("="*80)
    
    # Example 1: Project a young player
    # Replace with actual player names from your data
    example_players = df[df['career_year'] <= 3]['player_name'].unique()[:3]
    
    for player in example_players:
        try:
            projection = model.project_player_career(player_name=player, verbose=True)
            print("\n")
        except:
            continue
    
    # Step 8: Backtest the model
    backtest_results = model.backtest_model(test_year=2020, seasons_to_use=3)
    
    return model

# ============================================================================
# USAGE EXAMPLES
# ============================================================================

"""
USAGE EXAMPLES:

# 1. Run complete pipeline
model = main()

# 2. Project specific player
projection = model.project_player_career(player_name="Juan Soto")

# 3. Project player with custom data
custom_data = pd.DataFrame({
    'career_year': [1, 2, 3],
    'woba': [.340, .360, .380],
    'xwoba': [.335, .355, .375],
    'k_percent': [22, 21, 20],
    'bb_percent': [12, 13, 14],
    'iso': [.200, .220, .240],
    'hardhit_percent': [42, 44, 46],
    'barrels_per_pa_percent': [8, 9, 10],
    'estimated_age': [22, 23, 24],
    'pa': [500, 550, 600],
    'player_name': ['Ben Rice'] * 3
})

projection = model.project_player_career(current_seasons=custom_data)

# 4. Visualize specific player's career
model.plot_player_trajectory(player_name="Mike Trout")

# 5. Get cluster information
print(model.cluster_profiles)

# 6. Find similar players to a specific player
def find_similar_players(model, player_name, n=5):
    # Get player's cluster
    player_data = model.career_features[
        model.career_features['player_name'].str.contains(player_name, case=False)
    ]
    
    if len(player_data) == 0:
        print("Player not found")
        return None
    
    player_cluster = player_data['cluster'].iloc[0]
    
    # Get all players in same cluster
    similar = model.career_features[
        model.career_features['cluster'] == player_cluster
    ].sort_values('peak_woba', ascending=False)
    
    print(f"\nPlayers similar to {player_name}:")
    print(similar[['player_name', 'early_woba', 'peak_woba', 'career_length']].head(n))
    
    return similar.head(n)

# 7. Analyze a specific cluster
def analyze_cluster(model, cluster_id):
    cluster_players = model.career_features[
        model.career_features['cluster'] == cluster_id
    ]
    
    print(f"\nCluster {cluster_id} Analysis:")
    print(f"Number of players: {len(cluster_players)}")
    print(f"Average peak wOBA: {cluster_players['peak_woba'].mean():.3f}")
    print(f"Average career length: {cluster_players['career_length'].mean():.1f}")
    
    print("\nTop players in cluster:")
    print(cluster_players.nlargest(10, 'peak_woba')[['player_name', 'peak_woba', 'career_length']])
    
    return cluster_players

# 8. Save model for later use
import pickle

def save_model(model, filepath='career_trajectory_model.pkl'):
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")

def load_model(filepath='career_trajectory_model.pkl'):
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded from {filepath}")
    return model

# 9. Generate projections for entire rookie class
def project_rookie_class(model, year=2024):
    rookies = model.df[
        (model.df['year'] == year) & 
        (model.df['career_year'] == 1)
    ]['player_id'].unique()
    
    projections = []
    
    for rookie_id in rookies:
        try:
            proj = model.project_player_career(player_id=rookie_id, verbose=False)
            if proj:
                projections.append({
                    'player_name': proj['player_name'],
                    'predicted_cluster': proj['predicted_cluster'],
                    'confidence': proj['cluster_probabilities'][proj['predicted_cluster']],
                    'projected_peak_woba': proj['projections']['woba'].max()
                })
        except:
            continue
    
    proj_df = pd.DataFrame(projections).sort_values('projected_peak_woba', ascending=False)
    
    print(f"\n{year} Rookie Class Projections:")
    print(proj_df.head(20))
    
    return proj_df

# 10. Compare projections to actual outcomes
def compare_projection_to_actual(model, player_name, projection_year):
    # Get projection as of projection_year
    early_data = model.df[
        (model.df['player_name'].str.contains(player_name, case=False)) &
        (model.df['year'] <= projection_year)
    ]
    
    if len(early_data) == 0:
        print("Player not found")
        return
    
    # Make projection
    projection = model.project_player_career(
        player_id=early_data['player_id'].iloc[0],
        verbose=False
    )
    
    # Get actual performance
    actual_data = model.df[
        (model.df['player_name'].str.contains(player_name, case=False)) &
        (model.df['year'] > projection_year)
    ]
    
    if len(actual_data) > 0:
        print(f"\nProjection vs Actual for {player_name} (projected in {projection_year}):")
        print("\nProjected future wOBA:")
        print(projection['projections'][['career_year', 'woba']])
        
        print("\nActual wOBA by year:")
        print(actual_data[['year', 'career_year', 'woba']])
        
        # Calculate error
        actual_avg = actual_data['woba'].mean()
        projected_avg = projection['projections']['woba'].mean()
        error = abs(actual_avg - projected_avg)
        
        print(f"\nAverage projected wOBA: {projected_avg:.3f}")
        print(f"Average actual wOBA: {actual_avg:.3f}")
        print(f"Error: {error:.3f}")
"""

if __name__ == "__main__":
    model = main()