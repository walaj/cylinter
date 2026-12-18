import os
import sys
import yaml
import logging

import pandas as pd

from ..utils import input_check, read_markers, get_filepath, reorganize_dfcolumns

logger = logging.getLogger(__name__)


def aggregateData(data, self, args):

    print()
    
    check, markers_filepath = input_check(self)

    markers, abx_channels = read_markers( 
        markers_filepath=markers_filepath,
        counterstain_channel=self.counterstainChannel,
        markers_to_exclude=self.markersToExclude, data=None
    )

    # initialize CyLinter QC report if it hasn't been already
    report_path = os.path.join(self.outDir, 'cylinter_report.yml')
    if not os.path.exists(report_path):
        with open(report_path, 'w') as f:
            yaml.dump({}, f)
    
    df_list = []
    channel_setlist = []
    sample_keys = [i for i in self.sampleNames.keys()]
    for key in sample_keys:
        
        if check == 'standard':
            sample = key
        else:
            sample = key.split('--')[0]
        
        if sample not in self.samplesToExclude:

            logger.info(f'IMPORTING sample {key}')

            file_path = get_filepath(self, check, sample, 'CSV')

            # Only parse the columns that are used downstream (markers not
            # in markersToExclude plus boilerplate columns). Feature tables
            # often carry many unused columns, and parsing them all costs
            # both time and memory.
            wanted = set(markers['marker_name']).union([
                'CellID', self.xCoordinateCol, self.yCoordinateCol, 'Area',
                'MajorAxisLength', 'MinorAxisLength', 'Eccentricity',
                'Solidity', 'Extent', 'Orientation'
            ])
            try:
                csv = pd.read_csv(file_path, usecols=lambda col: col in wanted)
            except Exception as e:
                logger.info(
                    f'Aborting; unable to read single-cell data table '
                    f'"{file_path}" ({e}).'
                )
                sys.exit()

            # select boilerplate columns
            cols = (
                [i for i in [j for j in markers['marker_name']] +
                 [i for i in ['CellID', self.xCoordinateCol, self.yCoordinateCol, 'Area', 'MajorAxisLength',
                              'MinorAxisLength', 'Eccentricity', 'Solidity', 'Extent',
                              'Orientation'] if i in csv.columns]]
            )

            # (for BAF project)
            # cols = (
            #     ['CellID', 'Area', 'Solidity', 'X_centroid', 'Y_centroid',
            #      'CytArea', 'CoreCoord', 'AreaSubstruct',
            #      'MeanInsideSubstruct', 'CoreFlag', 'Corenum'] +
            #     [i for i in markers['marker_name'] if i in csv.columns]
            #      )

            # (for SARDANA)
            # select boilerplate columns and use specific
            # mask quantifications for different antibodies
            # mask_dict = {
            #     'Hoechst0': 'nucleiRingMask',
            #     'Hoechst1': 'nucleiRingMask',
            #     'Hoechst2': 'nucleiRingMask',
            #     'anti_CD3': 'cytoRingMask',
            #     'anti_CD45RO': 'cytoRingMask',
            #     'Hoechst3': 'nucleiRingMask',
            #     'Keratin_570': 'cellRingMask',
            #     'aSMA_660': 'cellRingMask',
            #     'Hoechst4': 'nucleiRingMask',
            #     'CD4_488': 'cytoRingMask',
            #     'CD45_PE': 'cytoRingMask',
            #     'PD1_647': 'cytoRingMask',
            #     'Hoechst5': 'nucleiRingMask',
            #     'CD20_488': 'cytoRingMask',
            #     'CD68_555': 'cellRingMask',
            #     'CD8a_660': 'cytoRingMask',
            #     'Hoechst6': 'nucleiRingMask',
            #     'CD163_488': 'cellRingMask',
            #     'FOXP3_570': 'nucleiRingMask',
            #     'PDL1_647': 'cytoRingMask',
            #     'Hoechst7': 'nucleiRingMask',
            #     'Ecad_488': 'cellRingMask',
            #     'Vimentin_555': 'cellRingMask',
            #     'CDX2_647': 'cellRingMask',
            #     'Hoechst8': 'nucleiRingMask',
            #     'LaminABC_488': 'nucleiRingMask',
            #     'Desmin_555': 'cellRingMask',
            #     'CD31_647': 'nucleiRingMask',
            #     'Hoechst9': 'nucleiRingMask',
            #     'PCNA_488': 'nucleiRingMask',
            #     'CollagenIV_647': 'cellRingMask'}
            # cols = (
            #     ['CellID', 'X_centroid', 'Y_centroid', 'Area',
            #      'MajorAxisLength', 'MinorAxisLength',
            #      'Eccentricity', 'Solidity', 'Extent',
            #      'Orientation'] +
            #     [f'{i}_{mask_dict[i]}' for i
            #      in markers['marker_name']])
            
            try:
                csv = csv[cols]
            except KeyError as e:
                logger.info(
                    f'Aborting; some (or all) marker names in markers.csv do not appear '
                    f'as columns in the single-cell data table for sample {sample}. '
                    'Check for spelling and case.'
                )
                print(e)
                sys.exit()

            # convert centroid columns from physical units (e.g. microns) to
            # pixel units so they align with image and segmentation mask
            # arrays throughout the pipeline
            if self.pixelSize:
                csv[self.xCoordinateCol] = csv[self.xCoordinateCol] / self.pixelSize
                csv[self.yCoordinateCol] = csv[self.yCoordinateCol] / self.pixelSize

            # (for SARDANA)
            # trim mask object names from column headers
            # cols_update = [
            #     i.rsplit('_', 1)[0] if 'Mask' in i else
            #     i for i in csv.columns
            # ]
            # csv.columns = cols_update

            # add sample column
            csv['Sample'] = sample

            # add condition column
            csv['Condition'] = self.sampleConditionAbbrs[key]

            # add replicate column
            csv['Replicate'] = self.sampleReplicates[key]

            # append dataframe to list
            df_list.append(csv)

            # append the set of csv columns for sample to a list
            # this will be used to select columns shared among samples
            channel_setlist.append(set(csv.columns))

        else:
            logger.info(f'censoring sample {sample}')
    print()

    # stack dataframes row-wise
    if not df_list:
        logger.info(
            'Aborting; no samples to import. Check the sampleMetadata and '
            'samplesToExclude settings in cylinter_config.yml.'
        )
        sys.exit()

    data = pd.concat(df_list, axis=0)
    del df_list

    # only select channels shared among all samples
    channels_set = list(set.intersection(*channel_setlist))

    logger.info(f'{len(data.columns)} total columns')
    logger.info(f'{len(channels_set)} columns in common between all samples')

    before = set(data.columns)
    after = set(channels_set)
    if len(before.difference(after)) == 0:
        pass
    else:
        markers_to_drop = list(before.difference(after))
        print()
        logger.warning(
            f'Columns {markers_to_drop} are not in all'
            ' samples and will be dropped from downstream analysis.'
        )

    data = data[channels_set]

    # sort by Sample and CellID to be tidy
    data.sort_values(by=['Sample', 'CellID'], inplace=True)

    # assign global index
    data.reset_index(drop=True, inplace=True)

    # ensure MCMICRO-generated columns come first and
    # are in the same order as csv feature tables
    data = reorganize_dfcolumns(data, markers, self.dimensionEmbedding, self)

    print()
    print()
    return data
