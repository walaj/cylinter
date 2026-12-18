import pyarrow
import pyarrow.parquet
import pandas as pd
from . import components


# number of rows converted to Arrow and written per parquet row group
CHECKPOINT_BATCH_ROWS = 1_000_000


def save_checkpoint(data, config, module):
    module_name = module.__name__
    path = config.checkpoint_path / f"{module_name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    # pyarrow is called directly (rather than pandas' to_parquet) so that the
    # dataframe can be converted and written in batches. Converting the whole
    # dataframe at once creates a second, Arrow-formatted copy of it in
    # memory right when memory use is already at its peak.
    #
    # preserve_index=True stores the index as a regular column in every
    # batch, so all batches share a schema and the index round-trips intact.
    schema = pyarrow.Table.from_pandas(
        data.iloc[:0], preserve_index=True
    ).schema
    tmp_path = path.with_suffix('.parquet.tmp')
    with pyarrow.parquet.ParquetWriter(tmp_path, schema) as writer:
        for start in range(0, max(len(data), 1), CHECKPOINT_BATCH_ROWS):
            batch = pyarrow.Table.from_pandas(
                data.iloc[start:start + CHECKPOINT_BATCH_ROWS],
                schema=schema, preserve_index=True
            )
            writer.write_table(batch)
            del batch
    # write-then-rename so an interrupted run never leaves a truncated
    # checkpoint behind
    tmp_path.replace(path)


def run_pipeline(config, start_module_name):
    if (
        start_module_name is None
        or start_module_name == components.pipeline_module_names[0]
    ):
        start_index = 0
        data = None
    else:
        start_index = components.pipeline_module_names.index(start_module_name)
        previous_module_name = components.pipeline_module_names[start_index - 1]
        checkpoint_file_path = (
            config.checkpoint_path / f"{previous_module_name}.parquet"
        )
        if not checkpoint_file_path.exists():
            raise Exception(
                f"Checkpoint file for module {previous_module_name} not found"
            )
        data = pd.read_parquet(checkpoint_file_path)

    # make instance of the QC class
    qc = components.QC(
        inDir=config.inDir,
        outDir=config.outDir,
        sampleNames=config.sampleNames,
        sampleConditions=config.sampleConditions,
        sampleConditionAbbrs=config.sampleConditionAbbrs,
        sampleStatuses=config.sampleStatuses,
        sampleReplicates=config.sampleReplicates,
        samplesToExclude=config.samplesToExclude,
        counterstainChannel=config.counterstainChannel,
        markersToExclude=config.markersToExclude,
        xCoordinateCol=config.xCoordinateCol,
        yCoordinateCol=config.yCoordinateCol,
        pixelSize=config.pixelSize,

        delintMode=config.delintMode,
        showAbChannels=config.showAbChannels,
        samplesForROISelection=config.samplesForROISelection,
        autoArtifactDetection=config.autoArtifactDetection,
        artifactDetectionMethod=config.artifactDetectionMethod,

        numBinsIntensity=config.numBinsIntensity,

        numBinsArea=config.numBinsArea,

        numBinsCorrelation=config.numBinsCorrelation,

        hexbins=config.hexbins,
        hexbinGridSize=config.hexbinGridSize,

        metaQC=config.metaQC,

        channelExclusionsPCA=config.channelExclusionsPCA,
        samplesToRemovePCA=config.samplesToRemovePCA,
        dimensionPCA=config.dimensionPCA,
        pointSize=config.pointSize,
        labelPoints=config.labelPoints,
        distanceCutoff=config.distanceCutoff,
        conditionsToSilhouette=config.conditionsToSilhouette,

        gating=config.gating,
        channelExclusionsGating=config.channelExclusionsGating,
        samplesToRemoveGating=config.samplesToRemoveGating,
        vectorThreshold=config.vectorThreshold,
        classes=config.classes,

        embeddingAlgorithmQC=config.embeddingAlgorithmQC,
        embeddingAlgorithm=config.embeddingAlgorithm,
        channelExclusionsClusteringQC=config.channelExclusionsClusteringQC,
        channelExclusionsClustering=config.channelExclusionsClustering,
        normalizeTissueCounts=config.normalizeTissueCounts,
        samplesToRemoveClusteringQC=config.samplesToRemoveClusteringQC,
        samplesToRemoveClustering=config.samplesToRemoveClustering,
        percentDataPerChunk=config.percentDataPerChunk,
        fracForEmbedding=config.fracForEmbedding,
        dimensionEmbedding=config.dimensionEmbedding,
        colormapAnnotationQC=config.colormapAnnotationQC,
        colormapAnnotationClustering=config.colormapAnnotationClustering,

        perplexityQC=config.perplexityQC,
        perplexity=config.perplexity,
        earlyExaggerationQC=config.earlyExaggerationQC,
        earlyExaggeration=config.earlyExaggeration,
        learningRateTSNEQC=config.learningRateTSNEQC,
        learningRateTSNE=config.learningRateTSNE,
        metricQC=config.metricQC,
        metric=config.metric,
        randomStateQC=config.randomStateQC,
        randomStateTSNE=config.randomStateTSNE,

        nNeighborsQC=config.nNeighborsQC,
        nNeighbors=config.nNeighbors,
        learningRateUMAPQC=config.learningRateUMAPQC,
        learningRateUMAP=config.learningRateUMAP,
        minDistQC=config.minDistQC,
        minDist=config.minDist,
        repulsionStrengthQC=config.repulsionStrengthQC,
        repulsionStrength=config.repulsionStrength,
        randomStateUMAP=config.randomStateUMAP,

        controlGroups=config.controlGroups,
        denominatorCluster=config.denominatorCluster,
        FDRCorrection=config.FDRCorrection,

        numThumbnails=config.numThumbnails,
        windowSize=config.windowSize,
        segOutlines=config.segOutlines,
    )

    # start_idx = module_order[start_index:]
    for module in components.pipeline_modules[start_index:]:
        data = module(data, qc, config)  # getattr(qc, module)
        # data(config)
        save_checkpoint(data, config, module)
