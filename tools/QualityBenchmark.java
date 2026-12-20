import ru.coursework.digits.application.FineTuneUseCase;
import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.infrastructure.image.StandardImagePreprocessor;
import ru.coursework.digits.infrastructure.ml.DenseNeuralNetwork;
import ru.coursework.digits.infrastructure.mnist.IdxDigitDataset;
import ru.coursework.digits.infrastructure.model.BinaryModelStore;
import ru.coursework.digits.infrastructure.model.ReplaySampleStore;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public final class QualityBenchmark {
    public static void main(String[] args) throws Exception {
        Path data = Path.of(args[0]);
        var source = IdxDigitDataset.load(data.resolve("t10k-images-idx3-ubyte.gz"),
                data.resolve("t10k-labels-idx1-ubyte.gz"));
        var preprocessor = new StandardImagePreprocessor();
        var state = new BinaryModelStore().read(QualityBenchmark.class.getResourceAsStream("/model/mnist-mlp.bin"));
        var network = new DenseNeuralNetwork(784, state.hiddenSize(), 56L);
        network.restore(state);
        List<DigitSample> normalized = new ArrayList<>();

        for (int i = 0; i < source.size(); i++) {
            var sample = source.get(i);
            normalized.add(new DigitSample(preprocessor.normalize(sample.pixels()), sample.label()));
        }

        int[] before = correct(network, normalized);
        System.out.println("JAVA_BASELINE " + Arrays.stream(before).sum() + "/" + source.size());
        DigitSample difficult = normalized.stream()
                .filter(s -> s.label() == 8 && network.predict(s.pixels()).digit() != 8).findFirst().orElseThrow();
        List<DigitSample> heldOut = normalized.stream().filter(sample -> sample != difficult).toList();
        int[] counts = new int[10];
        heldOut.forEach(sample -> counts[sample.label()]++);
        double probabilityBefore = network.predict(difficult.pixels()).probabilities()[8];
        var fineTune = new FineTuneUseCase(network, new ReplaySampleStore().loadBundled());
        int accepted = 0;

        for (int i = 0; i < 30; i++) {
            if (fineTune.execute(difficult.pixels(), 8).applied()) {
                accepted++;
            }
        }

        int[] after = correct(network, heldOut);
        System.out.println("BEFORE_ON_HELD_OUT " + Arrays.stream(before).sum() + "/" + heldOut.size());
        System.out.println("AFTER_30_SAME_DIGIT_CORRECTIONS_ON_HELD_OUT "
                + Arrays.stream(after).sum() + "/" + heldOut.size());
        System.out.println("ACCEPTED " + accepted);
        System.out.println("CORRECTION_PROBABILITY " + probabilityBefore + " -> "
                + network.predict(difficult.pixels()).probabilities()[8]);
        System.out.println("CLASS_COUNTS " + Arrays.toString(counts));
        System.out.println("CLASS_BEFORE " + Arrays.toString(before));
        System.out.println("CLASS_AFTER " + Arrays.toString(after));
        int[] predictedCounts = new int[10];
        heldOut.forEach(s -> predictedCounts[network.predict(s.pixels()).digit()]++);
        System.out.println("PREDICTED_COUNTS " + Arrays.toString(predictedCounts));
        network.restore(state);
        int darkCorrect = 0, lightCorrect = 0;

        for (int i = 0; i < 1000; i++) {
            var sample = source.get(i);
            double[] pixels = sample.pixels();
            var dark = new BufferedImage(280, 280, BufferedImage.TYPE_INT_RGB);
            var light = new BufferedImage(280, 280, BufferedImage.TYPE_INT_RGB);

            for (int y = 0; y < 280; y++) {
                for (int x = 0; x < 280; x++) {
                    int ink = (int) Math.round(pixels[(y / 10) * 28 + x / 10] * 255);
                    dark.setRGB(x, y, (255 - ink) * 0x010101);
                    light.setRGB(x, y, ink * 0x010101);
                }
            }

            if (network.predict(preprocessor.preprocess(dark)).digit() == sample.label()) {
                darkCorrect++;
            }

            if (network.predict(preprocessor.preprocess(light)).digit() == sample.label()) {
                lightCorrect++;
            }
        }

        System.out.println("280PX_DARK_ON_WHITE " + darkCorrect + "/1000");
        System.out.println("280PX_WHITE_ON_BLACK " + lightCorrect + "/1000");

        if (Arrays.stream(before).sum() < 9800 || Arrays.stream(after).sum() < 9750) {
            throw new AssertionError("Recognition or fine-tuning regressed");
        }
    }

    private static int[] correct(DenseNeuralNetwork network, List<DigitSample> samples) {
        int[] result = new int[10];

        for (var sample : samples) {
            if (network.predict(sample.pixels()).digit() == sample.label()) {
                result[sample.label()]++;
            }
        }

        return result;
    }
}
