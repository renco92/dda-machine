#%%
"""
Hierarchical Channel Attribution Model
========================================
Handles N levels of granularity: Channel → Subchannel → Creative → AdVariant → etc.
Each level learns its own embedding, and they combine to form the final representation.

This allows the model to learn:
- Fine-grained patterns (specific creatives)
- Mid-level patterns (subchannels) 
- Coarse patterns (channels)
- While knowing which channel each creative belongs to
"""

import pandas as pd
import numpy as np
import random
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# STEP 1: Generate Hierarchical Synthetic Data
# ============================================================================

# Define the hierarchy (N levels - configurable!)
HIERARCHY = {
    'Level_0_Channel': ['Display', 'Paid Social', 'Paid Search', 'Organic Search', 'CRM', 'Affiliate', 'OTT'],
    'Level_1_Subchannel': {
        'Display': ['Banner', 'Video', 'Native', 'Rich Media'],
        'Paid Social': ['Facebook', 'Instagram', 'LinkedIn', 'TikTok'],
        'Paid Search': ['Brand', 'Non-Brand', 'Shopping', 'Performance Max'],
        'Organic Search': ['Blog', 'SEO Pages', 'Support'],
        'CRM': ['Email', 'SMS', 'Push'],
        'Affiliate': ['Content', 'Coupon', 'Loyalty'],
        'OTT': ['CTV', 'Linear', 'OTT Apps']
    },
    'Level_2_Creative': {
        'Banner': ['Summer_Sale', 'Brand_Awareness', 'Retargeting', 'Holiday_Promo'],
        'Video': ['Product_Demo', 'Testimonial', 'How_To', 'Brand_Story'],
        'Native': ['Sponsored_Content', 'In_Feed', 'Recommendation_Widget'],
        'Rich Media': ['Interactive_Ads', 'Expandable', 'Carousel'],
        'Facebook': ['Carousel', 'Single_Image', 'Video_Ads', 'Collection'],
        'Instagram': ['Stories', 'Reels', 'Feed_Posts', 'IGTV'],
        'LinkedIn': ['Sponsored_Content', 'Message_Ads', 'Document_Ads'],
        'TikTok': ['In_Feed', 'TopView', 'Branded_Takeover'],
        'Brand': ['Brand_Exact', 'Brand_Phrase', 'Brand_Broad'],
        'Non_Brand': ['Product_Exact', 'Product_Phrase', 'Product_Category'],
        'Shopping': ['Product_Listings', 'Showcase', 'Show_Promotions'],
        'Performance Max': ['Dynamic_Retargeting', 'New_Customers', 'Cross_Sell'],
        'Blog': ['How_To_Guides', 'Industry_News', 'Product_Reviews'],
        'SEO Pages': ['Category_Pages', 'Product_Pages', 'Landing_Pages'],
        'Support': ['Help_Center', 'FAQ', 'Chatbot'],
        'Email': ['Newsletter', 'Promotional', 'Transactional', 'Welcome'],
        'SMS': ['Promotional_SMS', 'Transactional_SMS', '2FA'],
        'Push': ['App_Push', 'Web_Push', 'Abandoned_Cart'],
        'Content': ['Reviews', 'Guides', 'Roundups'],
        'Coupon': ['First_Purchase', 'Loyalty_Rewards', 'Seasonal'],
        'Loyalty': ['Points_Redemption', 'Tier_Upgrades', 'Birthday'],
        'CTV': ['Pre_Roll', 'Mid_Roll', 'Addressable'],
        'Linear': ['Prime_Time', 'Day_Part', 'Sports'],
        'OTT Apps': ['Hulu', 'Roku', 'FireTV', 'AppleTV']
    }
}

# Convert hierarchy to flat list of touchpoints
def generate_touchpoint(hierarchy, level=0, prefix=""):
    """Recursively generate touchpoints at all levels"""
    if level >= len(HIERARCHY):
        return [prefix] if prefix else []
    
    level_name = list(HIERARCHY.keys())[level]
    items = HIERARCHY[level_name]
    
    results = []
    for item in items:
        new_prefix = item if level == 0 else f"{prefix}|{item}" if prefix else item
        results.extend(generate_touchpoint(hierarchy, level + 1, new_prefix))
    
    return results

# Generate all possible touchpoints
all_touchpoints = generate_touchpoint(HIERARCHY)
print(f"Total unique touchpoints in hierarchy: {len(all_touchpoints)}")
print(f"Hierarchy depth: {len(HIERARCHY)} levels")

# Show hierarchy structure
for level_name, values in HIERARCHY.items():
    if isinstance(values, dict):
        print(f"\n{level_name}: {sum(len(v) for v in values.values())} unique values across {len(values)} parent groups")
    else:
        print(f"{level_name}: {len(values)} unique values")

# %%
# ============================================================================
# STEP 2: Create Level-Aware Tokenization
# ============================================================================

class HierarchicalTokenizer:
    """
    Tokenizer that handles N hierarchy levels.
    Creates separate vocabularies for each level.
    """
    
    def __init__(self, hierarchy):
        self.hierarchy = hierarchy
        self.level_names = list(hierarchy.keys())
        self.level_vocabs = {}
        self.level_offsets = {}
        
        # Build vocabulary for each level
        offset = 1  # 0 is padding
        for level_idx, level_name in enumerate(self.level_names):
            level_values = hierarchy[level_name]
            
            if isinstance(level_values, dict):
                # This level depends on parent level
                unique_values = set()
                for parent_values in level_values.values():
                    unique_values.update(parent_values)
                level_values = list(unique_values)
            else:
                level_values = list(level_values)
            
            self.level_vocabs[level_idx] = {v: i + offset for i, v in enumerate(level_values)}
            self.level_offsets[level_idx] = offset
            offset += len(level_values)
        
        self.pad_token = 0
        self.total_vocab_size = offset
        
        print(f"\nTokenizer created with {self.total_vocab_size} total tokens")
        for idx, (name, vocab) in enumerate(self.level_vocabs.items()):
            print(f"  Level {idx} ({self.level_names[idx]}): {len(vocab)} unique values")
    
    def encode(self, touchpoint):
        """Encode a touchpoint into multi-level tokens"""
        if touchpoint is None:
            return tuple(0 for _ in self.level_names)
        
        parts = touchpoint.split('|')
        tokens = []
        
        for level_idx in range(len(self.level_names)):
            if level_idx < len(parts):
                token = self.level_vocabs[level_idx].get(parts[level_idx], 0)
            else:
                token = 0
            tokens.append(token)
        
        return tuple(tokens)
    
    def get_level_name(self, level_idx):
        return self.level_names[level_idx]

tokenizer = HierarchicalTokenizer(HIERARCHY)

# %%
# ============================================================================
# STEP 3: Generate Training Data
# ============================================================================

def generate_hierarchical_paths(convCount=300, nonConvCount=900):
    """Generate paths with hierarchical touchpoints"""
    
    # Define which combinations drive conversions
    # Higher levels (channel) matter more
    high_value_channels = ['Paid Search', 'Organic Search', 'CRM']
    low_value_channels = ['Display', 'Affiliate', 'OTT']
    
    def get_weighted_touchpoint(converted):
        """Pick a touchpoint based on conversion likelihood"""
        if converted:
            # Favor high-value channels
            weights = []
            for tp in all_touchpoints:
                channel = tp.split('|')[0]
                if channel in high_value_channels:
                    weights.append(0.3)
                elif channel in low_value_channels:
                    weights.append(0.05)
                else:
                    weights.append(0.15)
        else:
            # Favor low-value channels
            weights = []
            for tp in all_touchpoints:
                channel = tp.split('|')[0]
                if channel in low_value_channels:
                    weights.append(0.3)
                elif channel in high_value_channels:
                    weights.append(0.05)
                else:
                    weights.append(0.15)
        
        # Normalize weights
        total = sum(weights)
        weights = [w/total for w in weights]
        
        return random.choices(all_touchpoints, weights=weights)[0]
    
    # Generate converting paths
    pathDF = pd.DataFrame()
    
    for i in range(convCount):
        path_id = f"conv_{i}"
        num_touches = random.randint(2, 10)
        
        for j in range(num_touches):
            touchpoint = get_weighted_touchpoint(converted=True)
            row = pd.DataFrame({
                'path_id': [path_id],
                'touchpoint': [touchpoint],
                'tp_order': [j],
                'converted': [1]
            })
            pathDF = pd.concat([pathDF, row])
    
    # Generate non-converting paths
    for i in range(nonConvCount):
        path_id = f"nonconv_{i}"
        num_touches = random.randint(1, 15)
        
        for j in range(num_touches):
            touchpoint = get_weighted_touchpoint(converted=False)
            row = pd.DataFrame({
                'path_id': [path_id],
                'touchpoint': [touchpoint],
                'tp_order': [j],
                'converted': [0]
            })
            pathDF = pd.concat([pathDF, row])
    
    return pathDF.reset_index(drop=True)

print("\n" + "="*70)
print("Generating hierarchical training data...")
print("="*70)

pathDF = generate_hierarchical_paths(convCount=300, nonConvCount=900)

print(f"\nGenerated {len(pathDF)} touchpoints across {pathDF['path_id'].nunique()} paths")
print(f"  - Converting: {pathDF[pathDF['converted']==1]['path_id'].nunique()} paths")
print(f"  - Non-converting: {pathDF[pathDF['converted']==0]['path_id'].nunique()} paths")

# Encode touchpoints at all levels
for level_idx in range(len(HIERARCHY)):
    col_name = f'token_level_{level_idx}'
    pathDF[col_name] = pathDF['touchpoint'].apply(
        lambda x: tokenizer.encode(x)[level_idx]
    )

print("\nSample encoded data:")
print(pathDF.head())

# %%
# ============================================================================
# STEP 4: Build Hierarchical LSTM Model
# ============================================================================

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device('mps' if torch.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

class HierarchicalLSTM(nn.Module):
    """
    LSTM with hierarchical embeddings.
    Each level gets its own embedding, then they're combined.
    
    This allows the model to learn:
    - Level-specific patterns (specific creatives)
    - Shared patterns within channel (all Display ads related)
    """
    
    def __init__(self, tokenizer, embed_dim=48, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        
        self.tokenizer = tokenizer
        self.num_levels = len(tokenizer.level_names)
        self.embed_dim = embed_dim
        
        # Each level gets its own embedding table
        vocab_sizes = [len(vocab) for vocab in tokenizer.level_vocabs.values()]
        self.level_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)  # +1 for safety
            for vocab_size in vocab_sizes
        ])
        
        # Combined embedding dimension = embed_dim * num_levels
        combined_dim = embed_dim * self.num_levels
        
        self.lstm = nn.LSTM(combined_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0,
                           bidirectional=True)
        
        # Conversion head
        self.conv_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Multi-level prediction heads (for next touchpoint at each level)
        self.level_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, vs + 1)
            )
            for vs in vocab_sizes
        ])
        
    def forward(self, x_level_tokens):
        """
        x_level_tokens: tuple of (batch, seq_len) tensors, one per level
        """
        # Get embedding for each level
        level_embeds = []
        for level_idx, tokens in enumerate(x_level_tokens):
            emb = self.level_embeddings[level_idx](tokens)
            level_embeds.append(emb)
        
        # Concatenate all level embeddings
        combined = torch.cat(level_embeds, dim=-1)  # (batch, seq_len, embed_dim * num_levels)
        
        # LSTM
        lstm_out, _ = self.lstm(combined)
        last_out = lstm_out[:, -1, :]
        
        # Conversion probability
        conv_prob = self.conv_head(last_out)
        
        # Next token predictions for each level
        level_preds = [head(last_out) for head in self.level_heads]
        
        return level_preds, conv_prob

# %%
# ============================================================================
# STEP 5: Prepare Training Data
# ============================================================================

MAX_LEN = 15
NUM_LEVELS = len(HIERARCHY)

def create_hierarchical_sequences(df, max_len=MAX_LEN):
    """Create sequences with multi-level tokens"""
    sequences = [[] for _ in range(NUM_LEVELS)]
    labels = [[] for _ in range(NUM_LEVELS)]
    conv_labels = []
    
    for path_id, group in df.groupby('path_id'):
        tokens_list = []
        for level_idx in range(NUM_LEVELS):
            col = f'token_level_{level_idx}'
            tokens_list.append(group[col].tolist())
        
        converted = group['converted'].iloc[0]
        
        for seq_len in range(1, min(len(tokens_list[0]), max_len)):
            # Input sequence (all levels)
            level_seqs = []
            level_nexts = []
            
            for level_idx in range(NUM_LEVELS):
                seq = tokens_list[level_idx][:seq_len]
                next_token = tokens_list[level_idx][seq_len] if seq_len < len(tokens_list[level_idx]) else 0
                
                # Pad
                padded = seq + [0] * (max_len - len(seq))
                level_seqs.append(padded)
                level_nexts.append(next_token)
            
            for idx in range(NUM_LEVELS):
                sequences[idx].append(level_seqs[idx])
                labels[idx].append(level_nexts[idx])
            
            conv_labels.append(converted)
    
    # Convert to tensors
    sequence_tensors = [torch.LongTensor(s) for s in sequences]
    label_tensors = [torch.LongTensor(l) for l in labels]
    conv_tensor = torch.FloatTensor(conv_labels)
    
    return sequence_tensors, label_tensors, conv_tensor

X_levels, y_levels, y_conv = create_hierarchical_sequences(pathDF, MAX_LEN)

print(f"\nTraining data:")
for idx, name in enumerate(tokenizer.level_names):
    print(f"  {name}: {X_levels[idx].shape[0]} sequences")

# %%
# ============================================================================
# STEP 6: Train the Model
# ============================================================================

model = HierarchicalLSTM(
    tokenizer=tokenizer,
    embed_dim=48,
    hidden_dim=128,
    num_layers=2,
    dropout=0.3
).to(device)

print(f"\nModel: {sum(p.numel() for p in model.parameters())} parameters")

# Training setup
train_dataset = TensorDataset(*X_levels, *y_levels, y_conv)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

criterion = nn.CrossEntropyLoss(ignore_index=0)
conv_criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 25
print(f"\nTraining for {EPOCHS} epochs...")

model.train()
for epoch in range(EPOCHS):
    total_loss = 0
    total_conv_loss = 0
    correct = [0] * NUM_LEVELS
    total = [0] * NUM_LEVELS
    conv_correct = 0
    total_samples = 0
    
    for batch in train_loader:
        # Unpack batch
        x_levels = [b.to(device) for b in batch[:NUM_LEVELS]]
        y_level_labels = [b.to(device) for b in batch[NUM_LEVELS:-1]]
        y_conv_label = batch[-1].to(device)
        
        optimizer.zero_grad()
        
        # Forward
        level_logits, conv_prob = model(x_levels)
        
        # Calculate losses
        lm_loss = sum(criterion(logits, labels) for logits, labels in zip(level_logits, y_level_labels))
        conv_loss = conv_criterion(conv_prob.squeeze(), y_conv_label)
        
        loss = lm_loss + 0.5 * conv_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += lm_loss.item()
        total_conv_loss += conv_loss.item()
        
        # Accuracy
        for idx, (logits, labels) in enumerate(zip(level_logits, y_level_labels)):
            preds = logits.argmax(dim=-1)
            correct[idx] += ((preds == labels) & (labels != 0)).sum().item()
            total[idx] += (labels != 0).sum().item()
        
        conv_correct += ((conv_prob.squeeze() > 0.5) == y_conv_label.bool()).sum().item()
        total_samples += len(y_conv_label)
    
    if (epoch + 1) % 5 == 0:
        avg_acc = np.mean([c/t if t > 0 else 0 for c, t in zip(correct, total)])
        print(f"Epoch {epoch+1:2d}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Conv Acc: {conv_correct/total_samples:.1%} | Avg LM Acc: {avg_acc:.1%}")

print("Training complete!")

# %%
# ============================================================================
# STEP 7: Hierarchical Attribution Analysis
# ============================================================================

model.eval()

def forecast_hierarchical_conversion(touchpoints, model, tokenizer):
    """Forecast conversion for a hierarchical path"""
    # Encode at all levels
    level_seqs = []
    for level_idx in range(NUM_LEVELS):
        tokens = [tokenizer.encode(tp)[level_idx] for tp in touchpoints]
        padded = tokens + [0] * (MAX_LEN - len(tokens))
        level_seqs.append(torch.LongTensor([padded]).to(device))
    
    with torch.no_grad():
        _, conv_prob = model(level_seqs)
    
    return conv_prob.item()

def calculate_hierarchical_attribution(touchpoints, model, tokenizer):
    """
    Calculate attribution at each hierarchical level.
    """
    full_prob = forecast_hierarchical_conversion(touchpoints, model, tokenizer)
    
    # Attribution by level
    level_attribution = {}
    for level_idx, level_name in enumerate(tokenizer.level_names):
        level_values = tokenizer.level_vocabs[level_idx]
        
        # Group touchpoints by this level
        level_groups = defaultdict(list)
        for tp in touchpoints:
            parts = tp.split('|')
            if level_idx < len(parts):
                level_groups[parts[level_idx]].append(tp)
        
        # Calculate attribution for each value in this level
        value_credits = {}
        for value, sub_path in level_groups.items():
            # Remove all touchpoints with this value
            test_path = [tp for tp in touchpoints if not tp.startswith(value + '|') and (level_idx == 0 or value not in tp)]
            
            if test_path:
                test_prob = forecast_hierarchical_conversion(test_path, model, tokenizer)
            else:
                test_prob = 0
            
            value_credits[value] = (full_prob - test_prob) * 100
        
        level_attribution[level_name] = value_credits
    
    return level_attribution

# Test with sample paths
test_paths = [
    ['Paid Search|Brand|Summer_Sale'],
    ['Display|Video|Brand_Story', 'Paid Search|Non_Brand|Product_Category'],
    ['Display|Banner|Retargeting', 'Paid Search|Brand|Brand_Exact', 'CRM|Email|Welcome'],
]

print("\n" + "="*70)
print("HIERARCHICAL ATTRIBUTION ANALYSIS")
print("="*70)

for path in test_paths:
    prob = forecast_hierarchical_conversion(path, model, tokenizer)
    attrs = calculate_hierarchical_attribution(path, model, tokenizer)
    
    print(f"\nPath: {' → '.join(path)}")
    print(f"Conversion: {prob:.1%}")
    
    for level_name, credits in attrs.items():
        print(f"\n  {level_name}:")
        for value, credit in sorted(credits.items(), key=lambda x: x[1], reverse=True):
            print(f"    {value}: {credit:+.2f}%")

# %%
# ============================================================================
# STEP 8: Aggregate Attribution by Level
# ============================================================================

print("\n" + "="*70)
print("AGGREGATE ATTRIBUTION BY HIERARCHICAL LEVEL")
print("="*70)

def aggregate_all_attribution(pathDF, model, tokenizer, sample_size=200):
    """Aggregate attribution across all paths"""
    
    # Sample paths
    path_ids = pathDF['path_id'].unique()[:sample_size]
    
    level_totals = {level: defaultdict(float) for level in tokenizer.level_names}
    
    for path_id in path_ids:
        path_data = pathDF[pathDF['path_id'] == path_id]
        touchpoints = path_data['touchpoint'].tolist()
        
        attrs = calculate_hierarchical_attribution(touchpoints, model, tokenizer)
        
        for level_name, credits in attrs.items():
            for value, credit in credits.items():
                level_totals[level_name][value] += credit
    
    return level_totals

print("\nCalculating aggregate attribution (this may take a moment)...")
level_totals = aggregate_all_attribution(pathDF, model, tokenizer, sample_size=200)

for level_name, credits in level_totals.items():
    print(f"\n{'='*60}")
    print(f"LEVEL: {level_name}")
    print(f"{'='*60}")
    
    sorted_credits = sorted(credits.items(), key=lambda x: x[1], reverse=True)
    print(f"{'Value':<30} {'Total Credit':>15}")
    print("-" * 45)
    
    for value, credit in sorted_credits[:10]:
        print(f"{value:<30} {credit:>+15.2f}")

# %%
# ============================================================================
# STEP 9: Cross-Level Insights
# ============================================================================

print("\n" + "="*70)
print("CROSS-LEVEL INSIGHTS")
print("="*70)

# Which subchannels within each channel drive most value?
print("\nChannel → Subchannel Performance:")
print("-" * 60)

for channel in HIERARCHY['Level_0_Channel']:
    if channel in level_totals['Level_0_Channel']:
        channel_credit = level_totals['Level_0_Channel'][channel]
        
        # Find best subchannel
        best_subchannel = None
        best_subchannel_credit = float('-inf')
        
        subchannel_prefix = f"{channel}|"
        for subchannel, credit in level_totals['Level_1_Subchannel'].items():
            if subchannel.startswith(subchannel_prefix) or subchannel in HIERARCHY['Level_1_Subchannel'].get(channel, []):
                if credit > best_subchannel_credit:
                    best_subchannel_credit = credit
                    best_subchannel = subchannel
        
        print(f"{channel}: {channel_credit:+.1f} total credit")
        if best_subchannel:
            print(f"  └─ Best subchannel: {best_subchannel} ({best_subchannel_credit:+.1f})")

# %%
# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*70)
print("SUMMARY: HIERARCHICAL ATTRIBUTION MODEL")
print("="*70)

print(f"""
✓ Model trained with {NUM_LEVELS} hierarchical levels:
  - Level 0: {len(tokenizer.level_vocabs[0])} channels
  - Level 1: {len(tokenizer.level_vocabs[1])} subchannels  
  - Level 2: {len(tokenizer.level_vocabs[2])} creatives

✓ Key capabilities:
  - Learns patterns at each level independently
  - Shares channel knowledge across subchannels/creatives
  - Outputs attribution at every hierarchical level
  - Enables cross-level analysis

✓ Use cases:
  - Compare channel performance (Level 0)
  - Compare subchannels within a channel (Level 1)
  - Compare creatives within a subchannel (Level 2)
  - Identify which creative types work best
""")
