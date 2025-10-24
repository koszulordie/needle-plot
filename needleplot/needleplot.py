import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np


class StackedBarPlot:
    def __init__(
        self,
        protein_length: int,
        table: pd.DataFrame,
    ):
        self.protein_length = protein_length
        self.table = table

    def plot(
        self,
        region_tracks=None,
        region_colors=None,
        numerical_columns=None,
        frequency_colors=None,  # dict: {'missense': 'orange', ...}
        numerical_colors=None,
        output_file=None,
        show=True,
        figsize=(16, 6),
        bar_width=1.  # thickness of the bar relative to the gap between positions
    ):
        region_tracks = region_tracks or {}
        region_colors = region_colors or {}
        numerical_columns = numerical_columns or []
        numerical_colors = numerical_colors or {}

        # --- Frequency columns and labels ---
        freq_cols = [c for c in self.table.columns if c.startswith('frequency_')]
        freq_labels = [c.replace('frequency_', '') for c in freq_cols]
        # Default color map if not provided
        default_colors = plt.cm.tab10.colors
        if frequency_colors is None:
            frequency_colors = {lbl: default_colors[i % len(default_colors)] for i, lbl in enumerate(freq_labels)}
        else:
            for i, lbl in enumerate(freq_labels):
                if lbl not in frequency_colors:
                    frequency_colors[lbl] = default_colors[i % len(default_colors)]

        region_track_labels = list(region_tracks.keys())
        n_region_tracks = len(region_track_labels)
        n_num_tracks = len(numerical_columns)
        n_tracks = 1 + n_region_tracks + n_num_tracks

        fig, axes = plt.subplots(
            n_tracks, 1,
            figsize=(figsize[0], max(figsize[1], n_tracks)),
            gridspec_kw={
                'height_ratios': [2] + [0.25] * n_region_tracks + [0.25] * n_num_tracks
            },
            sharex=True
        )
        if n_tracks == 1:
            axes = [axes]

        # --- Main stacked bar (needle) plot ---
        ax_main = axes[0]
        xvals = self.table['position'].values

        # Determine position gap and bar width
        if len(xvals) > 1:
            x_gap = np.median(np.diff(xvals))
        else:
            x_gap = 1.0
        bar_actual_width = bar_width * x_gap

        # Find the maximum total frequency for y-axis scaling
        total_freqs = self.table[freq_cols].sum(axis=1)
        y_max = total_freqs.max() * 1.1 + 1

        # Draw stacked bars at each position
        for i, row in self.table.iterrows():
            xpos = row['position']
            y_bottom = 0
            for lbl in freq_labels:
                freq = row['frequency_' + lbl]
                if freq > 0:
                    ax_main.bar(
                        xpos,
                        freq,
                        width=bar_actual_width,
                        bottom=y_bottom,
                        color=frequency_colors[lbl],
                        edgecolor='black',
                        linewidth=0.5,
                        align='center'
                    )
                    y_bottom += freq

        ax_main.set_ylim(0, y_max)
        ax_main.set_xlim(xvals[0] - x_gap / 2, xvals[-1] + x_gap / 2)
        ax_main.set_ylabel("Mutation Frequency")
        ax_main.set_title("Needle Plot (Stacked Needles)")

        # Axes spines: show left(y) spine and x-axis spine at the bottom only
        for pos, spine in ax_main.spines.items():
            if pos == "left":
                spine.set_visible(True)
                spine.set_linewidth(1.5)
            elif pos == "bottom":
                spine.set_visible(False)
            else:
                spine.set_visible(False)
        ax_main.tick_params(axis="x", labelbottom=False, bottom=False, top=False)

        # Add legend for mutation types
        legend_patches = [mpatches.Patch(color=frequency_colors[lbl], label=lbl) for lbl in freq_labels]
        ax_main.legend(handles=legend_patches, loc='upper right', title="Mutation type")

        # --- Region feature tracks (unchanged) ---
        for track_idx, track_label in enumerate(region_track_labels):
            region_cols = region_tracks[track_label]
            ax = axes[1 + track_idx]
            ax.set_xlim(xvals[0] - x_gap / 2, xvals[-1] + x_gap / 2)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.plot([xvals[0], xvals[-1]], [0.5, 0.5], color="#cccccc", lw=12, zorder=1, solid_capstyle='round')
            track_color = region_colors.get(track_label, None)
            colormap = plt.cm.get_cmap("tab10", len(region_cols))
            color_cycle = [track_color] * len(region_cols) if track_color else [colormap(i) for i in range(len(region_cols))]
            for ridx, region_col in enumerate(region_cols):
                region_vals = self.table[region_col].values
                positions = self.table['position'].values
                blocks = []
                in_region = False
                for idx, val in enumerate(region_vals):
                    pos = positions[idx]
                    if val == 1 and not in_region:
                        in_region = True
                        region_start = pos
                    if (val == 0 or idx == len(region_vals) - 1) and in_region:
                        in_region = False
                        region_end = pos if val == 1 and idx == len(region_vals) - 1 else positions[idx-1]
                        blocks.append((region_start, region_end))
                for start, end in blocks:
                    width = end - start + 1
                    box = mpatches.FancyBboxPatch(
                        (0.5 + start, 0.2), width, 0.6,
                        boxstyle="round,pad=0.05,rounding_size=0.12",
                        linewidth=1.5, edgecolor="black",
                        facecolor=color_cycle[ridx],
                        alpha=0.85, zorder=2
                    )
                    ax.add_patch(box)
                    if width >= 2:
                        ax.text(start + width/2, 0.5, region_col, va='center', ha='center', fontsize=10, zorder=3, color='black')
                    else:
                        ax.text(start + width/2, 0.5, region_col, va='center', ha='center', fontsize=8, zorder=3, color='black')
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_linewidth(1.5)
            for pos, spine in ax.spines.items():
                if pos != "left":
                    spine.set_visible(False)
            ax.tick_params(axis="x", labelbottom=False, bottom=False, top=False)
            ax.set_ylabel(track_label, rotation=0, ha='right', va='center', fontsize=11, labelpad=10)

        # --- Numerical feature tracks ---
        for j, numcol in enumerate(numerical_columns):
            ax = axes[1 + n_region_tracks + j]
            pos = self.table['position']
            vals = self.table[numcol]
            color = numerical_colors.get(numcol, "C1")
            ax.plot(pos, vals, color=color, marker="", lw=2)
            ax.set_xlim(xvals[0] - x_gap / 2, xvals[-1] + x_gap / 2)
            ax.set_ylabel(numcol, rotation=0, ha='right', va='center', fontsize=9, labelpad=10)
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_linewidth(1.5)
            for pos_, spine in ax.spines.items():
                if pos_ not in ["left", "bottom"]:
                    spine.set_visible(False)
            if j < n_num_tracks-1:
                ax.tick_params(axis="x", labelbottom=False, bottom=False, top=False)
                ax.spines["bottom"].set_visible(False)
            else:
                ax.set_xlabel("Protein Position")
                ax.spines["bottom"].set_visible(True)
                ax.spines["bottom"].set_linewidth(1.5)
                ax.tick_params(axis="x", labelbottom=True, bottom=True, top=False)

        plt.tight_layout(h_pad=1.2)
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        plt.close(fig)


class NeedlePlot:
    def __init__(
        self,
        protein_length: int,
        table: pd.DataFrame,
    ):
        self.protein_length = protein_length
        self.table = table

    def plot(
        self,
        region_tracks=None,  # dict: {track_label: [region_col1, region_col2, ...]}
        region_colors=None,  # dict: {track_label: color} or color for fallback
        numerical_columns=None,
        output_file=None,
        show=True,
        figsize=(16, 6)
    ):
        """
        region_tracks: dict mapping track label to a list of region columns
            Example: {'Main domains': ['DomainA', 'DomainB'], 'Other': ['DomainC']}
        region_colors: dict mapping track label to a matplotlib color, e.g. {'Main domains': '#aabbcc', ...}
            If not specified, default tab colors are used.
        numerical_columns: list of numerical columns to display as tracks
        """
        region_tracks = region_tracks or {}
        region_colors = region_colors or {}
        numerical_columns = numerical_columns or []
        region_track_labels = list(region_tracks.keys())
        n_region_tracks = len(region_track_labels)
        n_num_tracks = len(numerical_columns)
        n_tracks = 1 + n_region_tracks + n_num_tracks

        fig, axes = plt.subplots(
            n_tracks, 1,
            figsize=(figsize[0], max(figsize[1], n_tracks)),
            gridspec_kw={
                'height_ratios': [2] + [0.25] * n_region_tracks + [0.25] * n_num_tracks
            },
            sharex=True
        )
        if n_tracks == 1:
            axes = [axes]

        # --- Main needle/lollipop plot ---
        ax_main = axes[0]
        nonzero = self.table['frequency'] > 0
        ax_main.vlines(
            self.table.loc[nonzero, 'position'],
            0,
            self.table.loc[nonzero, 'frequency'],
            color='C0',
            zorder=2
        )
        ax_main.scatter(
            self.table.loc[nonzero, 'position'],
            self.table.loc[nonzero, 'frequency'],
            color='C0',
            edgecolor='k',
            zorder=3
        )
        ax_main.set_xlim(0.5, self.protein_length + 0.5)
        ax_main.set_ylabel("Mutation Frequency")
        ax_main.set_title("Needle Plot")

        # Axes spines: show left(y) spine and x-axis spine at the bottom only
        for pos, spine in ax_main.spines.items():
            if pos == "left":
                spine.set_visible(True)
                spine.set_linewidth(1.5)
            elif pos == "bottom":
                spine.set_visible(False)  # Only show at the bottom-most axis
            else:
                spine.set_visible(False)
        ax_main.tick_params(axis="x", labelbottom=False, bottom=False, top=False)

        # --- Region feature tracks ---
        for track_idx, track_label in enumerate(region_track_labels):
            region_cols = region_tracks[track_label]
            ax = axes[1 + track_idx]
            ax.set_xlim(0.5, self.protein_length + 0.5)
            ax.set_ylim(0, 1)
            ax.axis("off")
            # Add thick grey horizontal line
            ax.plot([1, self.protein_length], [0.5, 0.5], color="#cccccc", lw=12, zorder=1, solid_capstyle='round')
            track_color = region_colors.get(track_label, None)
            # Use a color cycle if not specified
            colormap = plt.cm.get_cmap("tab10", len(region_cols))
            color_cycle = [track_color] * len(region_cols) if track_color else [colormap(i) for i in range(len(region_cols))]
            # For each region in this track, find contiguous blocks of 1s and draw tightly
            for ridx, region_col in enumerate(region_cols):
                region_vals = self.table[region_col].values
                positions = self.table['position'].values
                blocks = []
                in_region = False
                for idx, val in enumerate(region_vals):
                    pos = positions[idx]
                    if val == 1 and not in_region:
                        in_region = True
                        region_start = pos
                    # End region if leaving or at last position
                    if (val == 0 or idx == len(region_vals) - 1) and in_region:
                        in_region = False
                        region_end = pos if val == 1 and idx == len(region_vals) - 1 else positions[idx-1]
                        blocks.append((region_start, region_end))
                # Draw blocks
                for start, end in blocks:
                    width = end - start + 1
                    box = mpatches.FancyBboxPatch(
                        (start, 0.2), width, 0.6,
                        boxstyle="round,pad=0.05,rounding_size=0.12",
                        linewidth=1.5, edgecolor="black",
                        facecolor=color_cycle[ridx],
                        alpha=0.85, zorder=2
                    )
                    ax.add_patch(box)
                    # Place region_col label only if large enough
                    if width >= 2:
                        ax.text(start + width/2, 0.5, region_col, va='center', ha='center', fontsize=10, zorder=3, color='black')
                    else:
                        ax.text(start + width/2, 0.5, region_col, va='center', ha='center', fontsize=7, zorder=3, color='black', rotation=90)
            # Y-axis spine for region tracks
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_linewidth(1.5)
            # Hide all other spines
            for pos, spine in ax.spines.items():
                if pos != "left":
                    spine.set_visible(False)
            ax.tick_params(axis="x", labelbottom=False, bottom=False, top=False)
            # Track label as y-label (subset/track name)
            ax.set_ylabel(track_label, rotation=0, ha='right', va='center', fontsize=11, labelpad=10)

        # --- Numerical feature tracks ---
        for j, numcol in enumerate(numerical_columns):
            ax = axes[1 + n_region_tracks + j]
            pos = self.table['position']
            vals = self.table[numcol]
            ax.plot(pos, vals, color="C1", marker="", lw=2)
            ax.set_xlim(0.5, self.protein_length + 0.5)
            ax.set_ylabel(numcol, rotation=0, ha='right', va='center', fontsize=9, labelpad=10)
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_linewidth(1.5)
            for pos_, spine in ax.spines.items():
                if pos_ not in ["left", "bottom"]:
                    spine.set_visible(False)
            if j < n_num_tracks-1:
                ax.tick_params(axis="x", labelbottom=False, bottom=False, top=False)
                ax.spines["bottom"].set_visible(False)
            else:
                ax.set_xlabel("Protein Position")
                ax.spines["bottom"].set_visible(True)
                ax.spines["bottom"].set_linewidth(1.5)
                ax.tick_params(axis="x", labelbottom=True, bottom=True, top=False)

        # --- Finalize ---
        plt.tight_layout(h_pad=1.2)
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        plt.close(fig)