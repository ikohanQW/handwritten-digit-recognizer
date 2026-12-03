package ru.coursework.digits.presentation.component;

import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.canvas.Canvas;
import javafx.scene.canvas.GraphicsContext;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.VBox;
import javafx.scene.paint.Color;
import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.model.NetworkInspection;

public final class LayerVisualizationPane extends VBox {
    private final Canvas inputCanvas = new Canvas(196, 196);
    private final Canvas weightCanvas = new Canvas(196, 196);
    private final Canvas activationCanvas = new Canvas(410, 72);
    private final ComboBox<Integer> neuronSelector = new ComboBox<>();
    private NetworkInspection inspection;

    public LayerVisualizationPane() {
        setSpacing(10);
        setPadding(new Insets(12));

        Label hint = new Label("Белое — активные пиксели; синий/красный — положительные/отрицательные веса.");
        hint.getStyleClass().add("muted");
        hint.setWrapText(true);

        VBox inputBox = labeled("Вход 28×28", inputCanvas);

        VBox weightsBox = labeled("Веса нейрона", weightCanvas);

        HBox images = new HBox(12, inputBox, weightsBox);
        HBox.setHgrow(inputBox, Priority.ALWAYS);
        HBox.setHgrow(weightsBox, Priority.ALWAYS);

        HBox selector = new HBox(8, new Label("Нейрон скрытого слоя:"), neuronSelector);
        selector.setAlignment(Pos.CENTER_LEFT);
        neuronSelector.setOnAction(event -> drawWeights());

        getChildren().addAll(hint, images, selector, new Label("Активации скрытого слоя"), activationCanvas);
        clearCanvas(inputCanvas, Color.rgb(20, 24, 34));
        clearCanvas(weightCanvas, Color.rgb(20, 24, 34));
        clearCanvas(activationCanvas, Color.rgb(20, 24, 34));
    }

    public void update(NetworkInspection value) {
        inspection = value;
        neuronSelector.getItems().clear();
        clearCanvas(inputCanvas, Color.rgb(20, 24, 34));
        clearCanvas(weightCanvas, Color.rgb(20, 24, 34));
        clearCanvas(activationCanvas, Color.rgb(20, 24, 34));

        if (value == null) {
            return;
        }

        for (int index = 0; index < value.hiddenSize(); index++) {
            neuronSelector.getItems().add(index);
        }
        neuronSelector.getSelectionModel().select(0);
        drawGrid(inputCanvas, value.input(), false);
        drawWeights();
        drawActivations(value.hiddenActivations());
    }

    private VBox labeled(String title, Canvas canvas) {
        Label label = new Label(title);
        label.getStyleClass().add("section-label");

        VBox box = new VBox(5, label, canvas);
        box.setAlignment(Pos.TOP_CENTER);

        return box;
    }

    private void drawWeights() {
        Integer neuron = neuronSelector.getValue();

        if (inspection == null || neuron == null) {
            return;
        }
        double[] all = inspection.firstLayerWeights();
        double[] weights = new double[DigitSample.PIXEL_COUNT];
        System.arraycopy(all, neuron * DigitSample.PIXEL_COUNT, weights, 0, weights.length);
        clearCanvas(weightCanvas, Color.rgb(20, 24, 34));
        drawGrid(weightCanvas, weights, true);
    }

    private void drawGrid(Canvas canvas, double[] values, boolean signed) {
        GraphicsContext graphics = canvas.getGraphicsContext2D();
        double cellWidth = canvas.getWidth() / DigitSample.WIDTH;
        double cellHeight = canvas.getHeight() / DigitSample.HEIGHT;
        double maximum = 1.0;

        if (signed) {
            maximum = 1e-9;

            for (double value : values) {
                maximum = Math.max(maximum, Math.abs(value));
            }
        }

        for (int y = 0; y < DigitSample.HEIGHT; y++) {
            for (int x = 0; x < DigitSample.WIDTH; x++) {
                double value = values[y * DigitSample.WIDTH + x];

                if (signed) {
                    double strength = Math.min(1.0, Math.abs(value) / maximum);
                    graphics.setFill(value >= 0
                            ? Color.rgb(35, 132, 255, strength)
                            : Color.rgb(244, 84, 102, strength));
                } else {
                    double gray = Math.max(0.0, Math.min(1.0, value));
                    graphics.setFill(Color.gray(gray));
                }
                graphics.fillRect(x * cellWidth, y * cellHeight, cellWidth + 0.4, cellHeight + 0.4);
            }
        }
    }

    private void drawActivations(double[] activations) {
        GraphicsContext graphics = activationCanvas.getGraphicsContext2D();
        clearCanvas(activationCanvas, Color.rgb(20, 24, 34));
        double maximum = 1e-9;

        for (double activation : activations) {
            maximum = Math.max(maximum, activation);
        }

        double gap = 3;
        double width = (activationCanvas.getWidth() - gap * (activations.length - 1)) / activations.length;

        for (int index = 0; index < activations.length; index++) {
            double ratio = activations[index] / maximum;
            double height = ratio * (activationCanvas.getHeight() - 8);
            graphics.setFill(Color.rgb(66, 211, 146));
            graphics.fillRoundRect(index * (width + gap), activationCanvas.getHeight() - height, width, height, 3, 3);
        }
    }

    private void clearCanvas(Canvas canvas, Color color) {
        GraphicsContext graphics = canvas.getGraphicsContext2D();
        graphics.setFill(color);
        graphics.fillRect(0, 0, canvas.getWidth(), canvas.getHeight());
    }
}
