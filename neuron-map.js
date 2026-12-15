// Neural network visualization canvas

const mapCanvas = document.getElementById("neuronMap");
const mapCtx = mapCanvas.getContext("2d");


// Draw an individual weighted connection

function drawConnection(start, end, contribution, max) {

    if (contribution === 0) return;

    const strength = Math.abs(contribution) / (max || 1);

    // Blue for positive, red for negative

    mapCtx.strokeStyle = contribution >= 0
        ? `rgba(88,166,255,${0.15 + 0.7 * strength})`
        : `rgba(248,81,73,${0.15 + 0.7 * strength})`;

    // Thicker lines represent stronger contributions

    mapCtx.lineWidth = 0.5 + 2 * strength;

    mapCtx.beginPath();
    mapCtx.moveTo(start.x, start.y);
    mapCtx.lineTo(end.x, end.y);
    mapCtx.stroke();
}


// Find the strongest weighted contributions

function strongest(values, count) {

    return values
        .map((value, index) => ({ value, index }))
        .sort((a, b) =>
            Math.abs(b.value) - Math.abs(a.value)
        )
        .slice(0, count);
}


// Update the network visualization

function updateNeuronMap(
    input = null,
    hidden = null,
    output = null
) {

    // Reset visualization background

    mapCtx.clearRect(0, 0, 900, 340);

    mapCtx.fillStyle = "#0d1117";
    mapCtx.fillRect(0, 0, 900, 340);


    // Check whether a prediction has been made

    const active = input !== null;

    const pixels = input || Array(784).fill(0);
    const activations = hidden || Array(64).fill(0);
    const probabilities = output || Array(10).fill(0);

    const prediction = active
        ? probabilities.indexOf(Math.max(...probabilities))
        : -1;


    // Input layer positions: 28 x 28 grid

    const inputPositions = pixels.map((_, i) => ({
        x: 30 + (i % 28) * 7,
        y: 75 + Math.floor(i / 28) * 7
    }));


    // Hidden layer positions: 8 x 8 grid

    const hiddenPositions = activations.map((_, i) => ({
        x: 365 + (i % 8) * 24,
        y: 85 + Math.floor(i / 8) * 24
    }));


    // Output layer positions

    const outputPositions = probabilities.map((_, i) => ({
        x: 750,
        y: 55 + i * 28
    }));

    let selectedHidden = -1;


    // Draw all 784 input pixels

    pixels.forEach((value, i) => {

        const position = inputPositions[i];
        const brightness = Math.round(value * 255);

        mapCtx.fillStyle =
            `rgb(${brightness},${brightness},${brightness})`;

        mapCtx.fillRect(
            position.x - 3,
            position.y - 3,
            6,
            6
        );
    });


    // Draw selected strongest weighted connections

    if (active) {

        // Contribution of each hidden neuron
        // to the predicted output logit

        const hiddenContributions = activations.map(
            (value, i) => value * W2[prediction][i]
        );


        // Select the 12 strongest hidden connections

        const topHidden = strongest(
            hiddenContributions, 12
        );

        const maxHidden = Math.abs(topHidden[0].value);


        // Draw connections from hidden layer
        // to the predicted output neuron

        topHidden.forEach(({ value, index }) => {

            drawConnection(
                hiddenPositions[index],
                outputPositions[prediction],
                value,
                maxHidden
            );
        });


        // Identify hidden neuron with largest
        // absolute contribution to predicted logit

        selectedHidden = topHidden[0].index;


        // Calculate each pixel's contribution
        // to the selected hidden neuron

        const inputContributions = pixels.map(
            (value, i) => value * W1[selectedHidden][i]
        );


        // Select 15 strongest input connections

        const topInput = strongest(
            inputContributions, 15
        );

        const maxInput = Math.abs(topInput[0].value);


        // Draw input-to-hidden connections

        topInput.forEach(({ value, index }) => {

            drawConnection(
                inputPositions[index],
                hiddenPositions[selectedHidden],
                value,
                maxInput
            );
        });
    }


    // Draw all 64 hidden neurons

    activations.forEach((value, i) => {

        const position = hiddenPositions[i];

        mapCtx.beginPath();

        mapCtx.arc(
            position.x,
            position.y,
            9,
            0,
            Math.PI * 2
        );


        // Brightness represents sigmoid activation

        mapCtx.fillStyle =
            `rgba(88,166,255,${0.08 + 0.92 * value})`;

        mapCtx.fill();


        // Highlight selected hidden neuron

        mapCtx.strokeStyle = i === selectedHidden
            ? "#f0e68c"
            : "#484f58";

        mapCtx.lineWidth = i === selectedHidden ? 2.5 : 1;

        mapCtx.stroke();
    });


    // Draw all 10 output neurons

    probabilities.forEach((value, i) => {

        const position = outputPositions[i];

        mapCtx.beginPath();

        mapCtx.arc(
            position.x,
            position.y,
            11,
            0,
            Math.PI * 2
        );


        // Highlight predicted digit in green

        mapCtx.fillStyle = i === prediction
            ? "#238636"
            : `rgba(88,166,255,${0.1 + 0.9 * value})`;

        mapCtx.fill();

        mapCtx.strokeStyle = "#8b949e";
        mapCtx.lineWidth = 1;

        mapCtx.stroke();


        // Digit labels

        mapCtx.fillStyle = "white";
        mapCtx.font = "14px Arial";
        mapCtx.textAlign = "center";

        mapCtx.fillText(
            i,
            position.x,
            position.y + 5
        );


        // Output probabilities

        mapCtx.textAlign = "left";

        mapCtx.fillText(
            active ? `${(value * 100).toFixed(1)}%` : "--",
            position.x + 22,
            position.y + 5
        );
    });


    // Draw layer headings

    mapCtx.fillStyle = "#e6edf3";
    mapCtx.font = "bold 17px Arial";
    mapCtx.textAlign = "center";

    mapCtx.fillText("Input Layer", 125, 25);
    mapCtx.fillText("Hidden Layer", 449, 25);
    mapCtx.fillText("Output Layer", 750, 25);


    // Draw neuron counts

    mapCtx.fillStyle = "#8b949e";
    mapCtx.font = "14px Arial";

    mapCtx.fillText("784 pixels", 125, 305);
    mapCtx.fillText("64 neurons", 449, 305);
    mapCtx.fillText("10 classes", 750, 330);


    // Display selected neuron information

    if (active) {

        mapCtx.fillStyle = "#f0e68c";
        mapCtx.font = "12px Arial";

        mapCtx.fillText(
            `Neuron ${selectedHidden + 1} | Activation: ${
                activations[selectedHidden].toFixed(3)
            }`,
            449,
            325
        );
    }
}


// Initialize empty visualization

updateNeuronMap();
