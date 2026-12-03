package ru.coursework.digits.application;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.model.NeuralNetworkState;
import ru.coursework.digits.domain.model.TrainingProgress;
import ru.coursework.digits.domain.model.TrainingSummary;
import ru.coursework.digits.domain.port.DigitDatasetPort;
import ru.coursework.digits.domain.port.NeuralNetworkPort;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

public final class TrainingUseCase {
    private final NeuralNetworkPort network;

    public TrainingUseCase(NeuralNetworkPort network) {
        this.network = network;
    }

    public TrainingSummary execute(DigitDatasetPort training, DigitDatasetPort validation,
                                   TrainingRequest request, Consumer<TrainingProgress> progressListener,
                                   BooleanSupplier cancelled) {
        int trainingCount = Math.min(training.size(), request.maximumTrainingSamples());
        int validationCount = Math.min(validation.size(), request.maximumValidationSamples());

        if (trainingCount < 1 || validationCount < 1) {
            throw new IllegalArgumentException("Обучающий и проверочный наборы не должны быть пустыми");
        }

        NeuralNetworkState original = network.snapshot();
        boolean committed = false;
        List<TrainingProgress> history = new ArrayList<>();

        try {
            Score baseline = evaluate(validation, validationCount, cancelled);
            Score best = baseline;
            NeuralNetworkState bestState = original;
            int selectedEpoch = 0;
            int[] order = new int[trainingCount];

            for (int i = 0; i < order.length; i++) {
                order[i] = i;
            }

            network.restore(original);
            Random random = new Random(56L);

            for (int epoch = 1; epoch <= request.epochs(); epoch++) {
                shuffle(order, random);
                double loss = 0.0;

                for (int start = 0; start < trainingCount; start += request.batchSize()) {
                    if (cancelled.getAsBoolean()) {
                        return new TrainingSummary(history, true, 0, baseline.accuracy(), baseline.accuracy());
                    }

                    int end = Math.min(start + request.batchSize(), trainingCount);
                    List<DigitSample> batch = new ArrayList<>(end - start);

                    for (int position = start; position < end; position++) {
                        batch.add(training.get(order[position]));
                    }

                    loss += network.trainBatch(batch, request.learningRate()) * batch.size();
                }

                Score score = evaluate(validation, validationCount, cancelled);

                if (cancelled.getAsBoolean()) {
                    return new TrainingSummary(history, true, 0, baseline.accuracy(), baseline.accuracy());
                }

                if (score.noClassWorseThan(baseline) && (score.accuracy() > best.accuracy()
                        || score.accuracy() == best.accuracy() && score.loss() < best.loss())) {
                    best = score;
                    bestState = network.snapshot();
                    selectedEpoch = epoch;
                }

                var progress = new TrainingProgress(epoch, request.epochs(), loss / trainingCount, score.accuracy());
                history.add(progress);
                progressListener.accept(progress);
            }

            if (cancelled.getAsBoolean()) {
                return new TrainingSummary(history, true, 0, baseline.accuracy(), baseline.accuracy());
            }

            network.restore(bestState);
            committed = true;

            return new TrainingSummary(history, false, selectedEpoch, baseline.accuracy(), best.accuracy());
        } finally {
            if (!committed) {
                network.restore(original);
            }
        }
    }

    private Score evaluate(DigitDatasetPort dataset, int count, BooleanSupplier cancelled) {
        int[] correct = new int[10];
        int total = 0;
        double loss = 0.0;

        for (int index = 0; index < count; index++) {
            if (cancelled.getAsBoolean()) {
                break;
            }

            DigitSample sample = dataset.get(index);
            var prediction = network.predict(sample.pixels());
            loss -= Math.log(Math.max(1e-12, prediction.probabilities()[sample.label()]));

            if (prediction.digit() == sample.label()) {
                correct[sample.label()]++;
                total++;
            }
        }

        return new Score(correct, total / (double) count, loss / count);
    }

    private void shuffle(int[] values, Random random) {
        for (int index = values.length - 1; index > 0; index--) {
            int other = random.nextInt(index + 1);
            int temporary = values[index];
            values[index] = values[other];
            values[other] = temporary;
        }
    }

    private record Score(int[] correct, double accuracy, double loss) {
        boolean noClassWorseThan(Score baseline) {
            for (int digit = 0; digit < 10; digit++) {
                if (correct[digit] < baseline.correct[digit]) {
                    return false;
                }
            }

            return true;
        }
    }
}
