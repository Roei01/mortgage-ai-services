const express = require("express");
const cors = require("cors");
const axios = require("axios");

const app = express();
app.use(cors());
app.use(express.json());

// ברירת מחדל – כתובות של שירותי backend
const ML_ADVISOR_URL = process.env.ML_ADVISOR_URL || "http://localhost:8000";

app.post("/api/mortgage/recommend", async (req, res) => {
  try {
    const response = await axios.post(`${ML_ADVISOR_URL}/recommend`, req.body);
    res.json(response.data);
  } catch (err) {
    console.error(err.message);
    res.status(500).json({ error: "ML service failed" });
  }
});

const PORT = process.env.PORT || 3001;
app.listen(PORT, () => {
  console.log(`API Gateway listening on port ${PORT}`);
});
