import os
import re
import sys
import yaml
import logging

import numpy as np
import pandas as pd

from natsort import natsorted

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.qt_compat import QtWidgets
from matplotlib.widgets import Slider, Button
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.backends.backend_qt5agg import (
    FigureCanvas, NavigationToolbar2QT as NavigationToolbar
)

from qtpy.QtCore import QTimer

import napari
from magicgui import magicgui

from ..utils import (
    input_check, read_markers, marker_channel_number, sort_qc_report,
    single_channel_pyramid, categorical_cmap, get_filepath, 
    reorganize_dfcolumns, compute_gmm, read_segmentation, remove_layer
)

logger = logging.getLogger(__name__)

arbitrary_selection_toggle = False
sample_index = 1


def callback(self, viewer, sample, samples_to_run, data, ratios_melt, initial_callback, selection_widget, selection_layout, hist_widget, hist_layout, cycles_dir, qc_report, report_path): 
    
    if sample in data['Sample'].unique():
        
        print()

        check, markers_filepath = input_check(self)

        # read marker metadata
        markers, abx_channels = read_markers( 
            markers_filepath=markers_filepath,
            counterstain_channel=self.counterstainChannel,
            markers_to_exclude=self.markersToExclude, data=None
        )

        # clear existing channels from Napari window if they exist
        viewer.layers.clear()

        # isolate sample data
        group = ratios_melt[ratios_melt['sample'] == sample]
        
        # loop over last cycle only
        cycle_ratio = group['cycle'].unique()[-1]

        # isolate ratio data
        cycle_data = group[group['cycle'] == cycle_ratio]
        first_dna = cycle_ratio.split('/')[0]
        last_dna = cycle_ratio.split('/')[1]
 
        # add last DNA image to Napari viewer
        file_path = get_filepath(self, check, sample, 'TIF')
        channel_number = marker_channel_number(self, markers, last_dna)
        dna_last, min, max, scale, units = single_channel_pyramid(
            file_path, channel=channel_number
        )
        viewer.add_image(
            dna_last, rgb=False, blending='additive', 
            colormap='magenta', name=last_dna,
            scale=scale, units=units, contrast_limits=(min, max)
        )

        # add first DNA image to Napari viewer
        file_path = get_filepath(self, check, sample, 'TIF')
        channel_number = marker_channel_number(self, markers, first_dna)
        dna_first, min, max, _, _ = single_channel_pyramid(
            file_path, channel=channel_number
        )
        viewer.add_image(
            dna_first, rgb=False, blending='additive',
            colormap='green', name=first_dna,
            scale=scale, units=units, contrast_limits=(min, max)
        )

        # add cell segmentation outlines to Napari viewer
        seg, min, max, _, _ = read_segmentation(
            self, check, sample
        )
        if seg is not None:
            viewer.add_image(
                seg, rgb=False, blending='additive',
                opacity=0.5, colormap='gray', visible=False,
                name='segmentation', scale=scale, units=units,
                contrast_limits=(min, max)
            )

        # remove hist_widget dock and layout attributes from layout if exist
        if not initial_callback:
            viewer.window.remove_dock_widget(hist_widget)

            count = hist_layout.count()
            for i in range(count - 1, -1, -1):
                item = hist_layout.itemAt(i)
                widget = item.widget()
                if widget:
                    widget.setParent(None)

        # generate a blank figure canvas
        canvas = FigureCanvas(Figure(figsize=(5.5, 4.5)))

        # add navigation tool bar and figure canvas to hist_layout
        hist_layout.addWidget(NavigationToolbar(canvas, hist_widget))
        hist_layout.addWidget(canvas)
        
        #######################################################################
        # plot histogram

        sns.set_style('whitegrid')

        # get figure object from canvas
        fig = canvas.figure

        fig.subplots_adjust(left=0.25, bottom=0.25)

        # set plot title
        log10 = '$Log_{10}$'
        fig.suptitle(
            f'Sample={sample}  {log10}({self.counterstainChannel}/{last_dna})',
            size=10
        )

        # get axis object from canvas
        ax = canvas.figure.subplots()
        ax2 = ax.twinx()

        # plot log(cycle 1/n) histogram for current sample
        counts, bins, patches = ax.hist(
            cycle_data['log10(ratio)'], bins=self.numBinsCorrelation,
            density=False, color='grey', ec='none', alpha=0.75,
            histtype='stepfilled', range=None, label='before'
        )

        ax.set_ylabel('Count', size=13)
        ax2.set_ylabel('GMM density')
        
        ax.tick_params(axis='x', labelsize=10)
        ax.tick_params(axis='y', labelsize=10)

        # add sliders to plot
        axcolor = 'lightgoldenrodyellow'
        axLowerCutoff = fig.add_axes(
            [0.25, 0.15, 0.65, 0.03], facecolor=axcolor)
        axUpperCutoff = fig.add_axes(
            [0.25, 0.1, 0.65, 0.03], facecolor=axcolor)

        # specify data range
        rnge = [bins.min(), bins.max()]

        # convert histogram data to 2D numpy array with 1 column to pass to GMM
        gmm_data = cycle_data['log10(ratio)'].values.reshape(-1, 1)

        # compute GMM
        comp_lower_percentile, comp_upper_percentile = compute_gmm(
            data=gmm_data, x_min=rnge[0], x_max=rnge[1], ax=ax2
        )
        try:
            lowerCutoff, upperCutoff = qc_report['cycleCorrelation'][sample]
            if lowerCutoff is None or upperCutoff is None:
                lowerCutoff, upperCutoff = (
                    comp_lower_percentile, comp_upper_percentile
                )

        except (TypeError, KeyError, ValueError):
            # use GMM to assign default lower and upper thresholds
            lowerCutoff, upperCutoff = (
                comp_lower_percentile, comp_upper_percentile
            )

        # add slider functionality
        sLower = Slider(
            axLowerCutoff, 'lowerCutoff', rnge[0], rnge[1],
            valinit=lowerCutoff, valstep=(rnge[1] / 100000))
        sLower.label.set_fontsize(11)
        sLower.label.set_color('b')
        sUpper = Slider(
            axUpperCutoff, 'upperCutoff', rnge[0], rnge[1],
            valinit=upperCutoff, valstep=(rnge[1] / 100000))
        sUpper.label.set_fontsize(11)
        sUpper.label.set_color('r')

        # specify function for updating sliders
        def update(val):

            # remove current lines
            [i.remove() for i in ax.get_lines()]

            # new cutoffs
            lowerCutoff = sLower.val
            upperCutoff = sUpper.val

            # update plot with cutoffs
            blueLine = ax.axvline(
                x=lowerCutoff, c='b', linewidth=2.5)
            redLine = ax.axvline(
                x=upperCutoff, c='r', linewidth=2.5)
            
            return lowerCutoff, upperCutoff

        # update sliders when moved
        sLower.on_changed(update)
        sUpper.on_changed(update)

        # add vbars to plot
        update(val=None)
        
        # add button to show selected centroids in Napari viewer
        button_ax = fig.add_axes([0.65, 0.025, 0.25, 0.06])
        button = Button(
            button_ax, 'Plot Points', color=axcolor, hovercolor='0.975'
        )
        button.label.set_fontsize(11)

        def apply_cutoffs(event):

            # get current cutoffs
            lowerCutoff, upperCutoff = update(val=None)

            # get indices in log(ratio) series outside
            # lower and upper cutoffs
            idxs = list(
                cycle_data['index'][
                    (cycle_data['log10(ratio)'] < lowerCutoff) |
                    (cycle_data['log10(ratio)'] > upperCutoff)])

            # filter group data by selecting
            # indices NOT in idxs
            sample_data = data[data['Sample'] == sample]
            drop_df = sample_data.index.isin(idxs)
            centroids = sample_data[
                [self.yCoordinateCol, self.xCoordinateCol]][~drop_df]

            # remove existing centroids, plot new centroid selection in Napari
            if not centroids.empty:
                remove_layer(viewer, 'Selected Cells')
                viewer.add_points(
                    centroids,
                    name='Selected Cells',
                    properties=None,
                    face_color='yellow',
                    border_color='k',
                    scale=scale, units=units,
                    border_width=0.0, size=7.0)

        # add button functionality
        button.on_clicked(apply_cutoffs)

        # maintain reference to button after exiting callback()
        button_ax._button = button
        
        # dock (or re-dock) hist_widget to Napari window 
        viewer.window.add_dock_widget(
            hist_widget, name=f'Log({first_dna}/{last_dna}) histogram',
            area='right'
        )

        # remove and re-dock selection_widget if it exists 
        # so hist_widget appears first in Napari window
        if not initial_callback:
            viewer.window.remove_dock_widget(selection_widget)
            viewer.window.add_dock_widget(
                selection_widget, name='Sample Selector', area='right'
            )

        #######################################################################
        
        @magicgui(
            layout='horizontal',
            call_button='Apply Gates and Move to Next Sample -->'
        )
        def next_sample(sample):

            global arbitrary_selection_toggle
            global sample_index
            
            # get current cutoffs
            lowerCutoff, upperCutoff = update(val=None)

            if lowerCutoff <= upperCutoff:
            
                # store cutoffs in QC report
                qc_report['cycleCorrelation'][sample] = [
                    float(lowerCutoff), float(upperCutoff)
                ]

                # sort and dump updated qc_report to YAML file
                qc_report_sorted = sort_qc_report(
                    qc_report, module='cycleCorrelation', order=None
                )
                f = open(report_path, 'w')
                yaml.dump(
                    qc_report_sorted, f, sort_keys=False, allow_unicode=False
                )
                
                napari.utils.notifications.show_info(
                    f'Sliders updated to ({lowerCutoff:.3f}, '
                    f'{upperCutoff:.3f})'
                )
                
                # go to next sample
                try:
                    if arbitrary_selection_toggle:
                        sample_index -= 1 

                    sample = samples_to_run[sample_index]
                    
                    initial_callback = False
                    callback(
                        self, viewer, sample, samples_to_run, data,
                        ratios_melt, initial_callback, selection_widget,
                        selection_layout, hist_widget, hist_layout,
                        cycles_dir, qc_report, report_path 
                    )

                    sample_index += 1
                    arbitrary_selection_toggle = False
                
                except IndexError:

                    print()
                    logger.info('Thresholding complete!')
                    QTimer().singleShot(0, viewer.close)

            else:
                napari.utils.notifications.show_warning(
                    'LowerCutoff (blue) must be lower than upperCutoff (red).'
                )
                pass
        
        next_sample.native.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Fixed,
        )
        
        # give next_sample access to sample variable passed to callback
        next_sample.sample.bind(sample)

        hist_layout.addWidget(next_sample.native)
        
        #######################################################################

        @magicgui(
            layout='vertical', call_button='Enter',
            sample={'choices': list(natsorted(data['Sample'].unique())), 
                    'label': 'Go to Sample'}
        )
        def sample_selector(sample: str):

            return sample

        sample_selector.native.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Fixed
        )

        # Set the current sample value immediately after creating the widget
        sample_selector.sample.value = sample

        if initial_callback:  
            selection_layout.addWidget(sample_selector.native)

        # call connect
        @sample_selector.called.connect
        def sample_callback(value: str):

            global arbitrary_selection_toggle

            sample = value

            initial_callback = False
            callback(
                self, viewer, sample, samples_to_run, data, ratios_melt,
                initial_callback, selection_widget, selection_layout,
                hist_widget, hist_layout, cycles_dir, qc_report, report_path
            )

            arbitrary_selection_toggle = True
        
        #######################################################################
        napari.utils.notifications.show_info(f'Viewing sample {sample}')
        
    else:
        print()
        napari.utils.notifications.show_warning(
            'Sample name not in filtered data.'
        )


def find_dna_cycles(columns, counterstain_channel):
    """Return (ordered DNA columns, DNA column of the last imaging cycle)."""

    dna_moniker = str(re.search(r'[^\W\d]+', counterstain_channel).group())
    dna_cycles = natsorted([i for i in columns if dna_moniker in i])
    last_ratio = natsorted(
        [f'{counterstain_channel}/{i}' for i in dna_cycles])[-1]
    return dna_cycles, last_ratio.split('/')[1]


def compute_cycle_ratio(data, counterstain_channel, last_dna_cycle):

    return np.log10(
        (data[counterstain_channel] + 0.001) / (data[last_dna_cycle] + 0.001)
    )


def melt_last_ratio(data, self):

    # Compute the log10 DNA ratio for the LAST imaging cycle only. This is
    # the only ratio the module uses (for gating and plotting), so computing
    # and melting the ratios of every cycle for every cell would just
    # multiply memory use by the number of cycles.
    dna_cycles, last_dna_cycle = find_dna_cycles(
        data.columns, self.counterstainChannel
    )
    last_ratio = f'{self.counterstainChannel}/{last_dna_cycle}'

    ratios_melt = pd.DataFrame({
        'sample': data['Sample'],
        'index': data.index,
        'cycle': last_ratio,
        'log10(ratio)': compute_cycle_ratio(
            data, self.counterstainChannel, last_dna_cycle
        ),
    }).reset_index(drop=True)

    # sort naturally on sample, then on index
    ratios_melt['sample'] = pd.Categorical(
        ratios_melt['sample'], ordered=True, 
        categories=natsorted(ratios_melt['sample'].unique())
    )
    ratios_melt = ratios_melt.sort_values(['sample', 'index'])

    # convert sample column back to strings
    ratios_melt['sample'] = ratios_melt['sample'].astype('str')

    return dna_cycles, ratios_melt


# main
def cycleCorrelation(data, self, args):

    check, markers_filepath = input_check(self)

    # read marker metadata
    markers, abx_channels = read_markers( 
        markers_filepath=markers_filepath,
        counterstain_channel=self.counterstainChannel,
        markers_to_exclude=self.markersToExclude, data=None
    )

    # create cycles directory if it doesn't already exist
    cycles_dir = os.path.join(self.outDir, 'cycles')
    if not os.path.exists(cycles_dir):
        os.makedirs(cycles_dir)
    
    # read QC report
    report_path = os.path.join(self.outDir, 'cylinter_report.yml')
    try:
        qc_report = yaml.safe_load(open(report_path))
        reload_report = False
        if qc_report is None:
            qc_report = {}
            reload_report = True
        if ('cycleCorrelation' not in qc_report or 
                qc_report['cycleCorrelation'] is None):
            qc_report['cycleCorrelation'] = {}
            reload_report = True
        if reload_report:
            qc_report_sorted = sort_qc_report(
                qc_report, module='cycleCorrelation', order=None
            )
            f = open(report_path, 'w')
            yaml.dump(
                qc_report_sorted, f, sort_keys=False, allow_unicode=False
            )
            qc_report = yaml.safe_load(open(report_path))
    except:
        logger.info(
            'Aborting; QC report missing from CyLinter output directory. '
            'Re-start pipeline from aggregateData module to '
            'initialize QC report.'
        )
        sys.exit()
    
    ##########################################################
    dna_cycles, ratios_melt = melt_last_ratio(data, self)

    ##########################################################
    
    # initialize Napari viewer
    viewer = napari.Viewer(title='CyLinter (Cycle Correlation)')

    # generate arbitrary sample selection Qt widget
    selection_widget = QtWidgets.QWidget()
    selection_layout = QtWidgets.QVBoxLayout(selection_widget)
    selection_widget.setSizePolicy(
        QtWidgets.QSizePolicy.Fixed,
        QtWidgets.QSizePolicy.Fixed,
    )
    
    # generate distribution Qt widget
    hist_widget = QtWidgets.QWidget()
    hist_layout = QtWidgets.QVBoxLayout(hist_widget)
    hist_widget.setFixedHeight(550)
    hist_widget.setMinimumWidth(550)
    
    # make a list of all samples in batch, select the first one
    # for which cutoffs have not been previously assigned,
    # and pass it to the callback
    samples = natsorted(data['Sample'].unique())
    
    if len(samples) == 0:
        print()
        logger.info(
            'Aborting; Single-cell data have not been selected for analysis. '
            'Re-run selectROIs module to select data points.'
        )
        sys.exit()
    
    else:
        samples_to_run = []
        for sample in samples:
            
            try:  
                lowerCutoff, upperCutoff = (
                    qc_report['cycleCorrelation'][sample]
                )
                if (not isinstance(lowerCutoff, float) or not
                        isinstance(upperCutoff, float)):
                    samples_to_run.append(sample)
                
            except: 
                samples_to_run.append(sample)
        
    try:
        sample = samples_to_run[0]
    
        initial_callback = True
        callback(
            self, viewer, sample, samples_to_run, data, ratios_melt,
            initial_callback, selection_widget, selection_layout,
            hist_widget, hist_layout, cycles_dir, qc_report, report_path
        )
        
        viewer.window.add_dock_widget(
            selection_widget, name='Sample Selector', area='right'
        )
        
        viewer.scale_bar.visible = True

        napari.run()

    except IndexError:
        logger.info('Thresholding complete!')
        QTimer().singleShot(0, viewer.close)
    
    print()

    return apply_cycle_cutoffs(
        data, self, qc_report, markers, samples, cycles_dir, dna_cycles,
        ratios_melt
    )


def apply_cycle_cutoffs(data, self, qc_report, markers, samples, cycles_dir, dna_cycles, ratios_melt):
    """Drop cells outside the cutoffs stored in qc_report['cycleCorrelation'].

    Shared by the napari module above and the browser interface
    (cylinter/web), so both produce identical checkpoints.
    """

    # save histogram plots with selected data highlighted

    plot_dir = os.path.join(cycles_dir, 'plots')
    if not os.path.exists(plot_dir):
        os.mkdir(plot_dir)
    
    # Apply the cutoffs stored in the QC report to ALL samples, not just
    # those thresholded during the current session. Otherwise, re-running
    # this module with previously saved cutoffs (or resuming an interrupted
    # session) would silently leave the earlier samples unfiltered.
    idxs_to_drop = {}
    for sample in samples:

        try:
            lowerCutoff, upperCutoff = qc_report['cycleCorrelation'][sample]
            float(lowerCutoff), float(upperCutoff)
        except (KeyError, TypeError, ValueError):
            logger.warning(
                f'No cutoffs found in QC report for sample {sample}; '
                'its cells are left unfiltered. Re-run the cycleCorrelation '
                'module to assign cutoffs.'
            )
            continue

        # isolate sample data
        group = ratios_melt[ratios_melt['sample'] == sample]
        
        # loop over last cycle only
        cycle_ratio = group['cycle'].unique()[-1]
        last_dna = cycle_ratio.split('/')[1]
        
        # isolate ratio data
        cycle_data = group[group['cycle'] == cycle_ratio]


        # select all data points if sliders were not adjusted
        if lowerCutoff == upperCutoff:
            logger.info(f'All data points selected for sample {sample}.')
            # select all data points if sliders were not adjusted
            lowerCutoff = cycle_data['log10(ratio)'].min()
            upperCutoff = cycle_data['log10(ratio)'].max()
        else:
            logger.info(
                f'Applying cutoffs ({lowerCutoff:.3f}, '
                f'{upperCutoff:.3f}) to sample {sample}'
            )

        # plot DNA ratio histogram BEFORE filtering
        fig, ax = plt.subplots()

        # plot DNA ratio histogram BEFORE filtering
        counts, bins, patches = plt.hist(
            cycle_data['log10(ratio)'], bins=self.numBinsCorrelation,
            density=False, color='b', ec='none', alpha=0.5,
            histtype='stepfilled', range=None, label='before'
        )

        # apply lower and upper cutoffs
        idxs = list(
            cycle_data['index'][
                (cycle_data['log10(ratio)'] < lowerCutoff) |
                (cycle_data['log10(ratio)'] > upperCutoff)]
        )

        cycle_data_filtered = cycle_data[~cycle_data['index'].isin(idxs)]

        # plot DNA ratio histogram AFTER filtering
        counts, bins, patches = plt.hist(
            cycle_data_filtered['log10(ratio)'], bins=bins,
            density=False, color='r', ec='none', alpha=0.5,
            histtype='stepfilled', range=None, label='before'
        )
        
        log10 = '$Log_{10}$'
        plt.xlabel(f'{log10}({self.counterstainChannel}/{last_dna}')
        plt.ylabel('Count')
        plt.title(f'Sample = {sample})', size=10)

        legend_elements = []
        legend_elements.append(
            Line2D([0], [0], marker='o', color='none',
                   label='excluded data',
                   markerfacecolor='b', alpha=0.5,
                   markeredgecolor='none', lw=0.001,
                   markersize=8))
        legend_elements.append(
            Line2D([0], [0], marker='o', color='none',
                   label='included data',
                   markerfacecolor='r', alpha=0.5,
                   markeredgecolor='none', lw=0.001,
                   markersize=8))
        plt.legend(
            handles=legend_elements, prop={'size': 10},
            loc='best')

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f'{sample}.pdf'))
        plt.close('all')

        idxs_to_drop[sample] = idxs

    # filter cells from all samples
    indices_to_drop = set()
    for k, v in idxs_to_drop.items():
        for idx in v:
            indices_to_drop.update(set([idx]))
    data = data.loc[~data.index.isin(indices_to_drop)]

    print()
    logger.info('Plotting cycle correlation graphs')
    
    # The scatter plots are drawn straight from the dataframe columns (one
    # facet per DNA cycle) rather than from a melted copy of the DNA columns
    # holding (cells x cycles) rows.
    facet_template = pd.DataFrame({
        'cycle': pd.Categorical(dna_cycles, categories=dna_cycles, ordered=True)
    })
    counterstain_values = data[self.counterstainChannel]

    # plot dna intensity correlation per cycle
    fig, ax = plt.subplots(figsize=(5, 5))

    g = sns.FacetGrid(
        facet_template, col='cycle', col_wrap=5,
        sharex=True, sharey=False
    )

    for cycle, facet_ax in g.axes_dict.items():
        facet_ax.scatter(
            counterstain_values, data[cycle],
            s=0.15, linewidth=0.0, marker='o', c='r'
        )
    g.set_titles()
    g.set(xlabel=None)
    g.set(ylabel=None)
    g.tight_layout()
    
    plt.savefig(
        os.path.join(plot_dir, 'correlation.png'), dpi=600, bbox_inches='tight'
    )
    plt.close('all')

    # plot dna intensity correlation per cycle (color by sample)
    fig, ax = plt.subplots(figsize=(5, 5))

    # build cmap
    plot_samples = natsorted(data['Sample'].unique())
    cmap = categorical_cmap(
        numUniqueSamples=len(plot_samples),
        numCatagories=10, cmap='tab10', continuous=False
    )

    sample_color_dict = dict(zip(plot_samples, cmap.colors))

    g = sns.FacetGrid(
        facet_template, col='cycle',
        col_wrap=5, sharex=True, sharey=False
    )

    for sam in plot_samples:
        sample_rows = data['Sample'] == sam
        sample_counterstain = counterstain_values[sample_rows]
        for cycle, facet_ax in g.axes_dict.items():
            facet_ax.scatter(
                sample_counterstain, data.loc[sample_rows, cycle],
                c=np.reshape(sample_color_dict[sam], (-1, 3)),
                s=0.15, linewidth=0.0, marker='o', label=sam
            )
    g.set_titles()
    g.set(xlabel=None)
    g.set(ylabel=None)
    g.tight_layout()
    
    plt.sca(g.axes.flat[-1])
    plt.legend(markerscale=10, bbox_to_anchor=(1.1, 1.05))

    plt.savefig(
        os.path.join(plot_dir, 'correlation_per_sample.png'),
        dpi=600, bbox_inches='tight'
    )
    plt.close('all')

    data = reorganize_dfcolumns(data, markers, self.dimensionEmbedding, self)

    print()
    print()
    return data
