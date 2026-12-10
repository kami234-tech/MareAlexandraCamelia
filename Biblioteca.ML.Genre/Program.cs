using System.Diagnostics;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.Text;

var ml = new MLContext(seed: 1);

IDataView data = ml.Data.LoadFromTextFile<BookText>(
    "book-descriptions.csv",
    hasHeader: true, separatorChar: ',', allowQuoting: true);

var split = ml.Data.TrainTestSplit(data, testFraction: 0.2);

var configs = new List<(string Name, IEstimator<ITransformer> Featurizer)>
{
    (
        "C1: FeaturizeText implicit (referinta)",
        ml.Transforms.Text.FeaturizeText("Features", nameof(BookText.Description))
    ),
    (
        "C2: Doar cuvinte (1-2 grame, fara char n-grams)",
        ml.Transforms.Text.FeaturizeText("Features", new TextFeaturizingEstimator.Options
        {
            WordFeatureExtractor = new WordBagEstimator.Options
            {
                NgramLength = 2,
                UseAllLengths = true,
                Weighting = NgramExtractingEstimator.WeightingCriteria.TfIdf
            },
            CharFeatureExtractor = null
        }, nameof(BookText.Description))
    ),
    (
        "C3: Cuvinte (1-2 grame) + Caractere (4-grame) TF-IDF",
        ml.Transforms.Text.FeaturizeText("Features", new TextFeaturizingEstimator.Options
        {
            WordFeatureExtractor = new WordBagEstimator.Options
            {
                NgramLength = 2,
                UseAllLengths = true,
                Weighting = NgramExtractingEstimator.WeightingCriteria.TfIdf
            },
            CharFeatureExtractor = new WordBagEstimator.Options
            {
                NgramLength = 4,
                UseAllLengths = false,
                Weighting = NgramExtractingEstimator.WeightingCriteria.TfIdf
            }
        }, nameof(BookText.Description))
    )
};

ITransformer? bestModel = null;
double bestMacroAccuracy = -1;
string bestConfigName = "";

Console.WriteLine("REZULTATE EXPERIMENT CLASIFICARE GEN\n");

foreach (var (name, featurizer) in configs)
{
    var sw = Stopwatch.StartNew();

    var pipeline = ml.Transforms.Conversion.MapValueToKey("Label", nameof(BookText.Genre))
        .Append(featurizer)
        .Append(ml.MulticlassClassification.Trainers.SdcaMaximumEntropy("Label", "Features"))
        .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

    var model = pipeline.Fit(split.TrainSet);
    sw.Stop();

    var metrics = ml.MulticlassClassification.Evaluate(model.Transform(split.TestSet));

    Console.WriteLine($"{name}");
    Console.WriteLine($"  MacroAccuracy : {metrics.MacroAccuracy:P2}");
    Console.WriteLine($"  MicroAccuracy : {metrics.MicroAccuracy:P2}");
    Console.WriteLine($"  LogLoss       : {metrics.LogLoss:F4}");
    Console.WriteLine($"  Timp antrenare: {sw.ElapsedMilliseconds} ms\n");

    if (metrics.MacroAccuracy > bestMacroAccuracy)
    {
        bestMacroAccuracy = metrics.MacroAccuracy;
        bestModel = model;
        bestConfigName = name;
    }
}

Console.WriteLine($"VARIANTA CASTIGATOARE: {bestConfigName} (MacroAccuracy: {bestMacroAccuracy:P2}) ===");

if (bestModel != null)
{
    ml.Model.Save(bestModel, data.Schema, "GenreClassifier.zip");

    var webModelPath = Path.Combine("..", "Biblioteca", "MLModels", "GenreClassifier.zip");
    if (Directory.Exists(Path.GetDirectoryName(webModelPath)))
    {
        File.Copy("GenreClassifier.zip", webModelPath, overwrite: true);
        Console.WriteLine($"Modelul a fost actualizat automat in: {webModelPath}");
    }
}

public class BookText
{
    [LoadColumn(0)] public string Description { get; set; } = "";
    [LoadColumn(1)] public string Genre { get; set; } = "";
}

public class GenrePrediction
{
    [ColumnName("PredictedLabel")] public string Genre { get; set; } = "";
    public float[] Score { get; set; } = [];
}