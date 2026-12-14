from pydantic import BaseModel, ConfigDict, Field


class IrisIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sepal_length: float = Field(gt=0, le=20)
    sepal_width: float = Field(gt=0, le=20)
    petal_length: float = Field(gt=0, le=20)
    petal_width: float = Field(gt=0, le=20)


class IrisOut(BaseModel):
    class_id: int
    label: str
    probabilities: dict[str, float]
