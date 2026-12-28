
from django import forms


class PatientPredictionForm(forms.Form):

    # Numerical features
    age = forms.FloatField(
        label="Age",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control", "placeholder": "Enter age"})
    )

    bp = forms.FloatField(
        label="Blood Pressure",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control", "placeholder": "Enter blood pressure"})
    )

    sg = forms.FloatField(
        label="Specific Gravity",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.001"})
    )

    al = forms.IntegerField(
        label="Albumin",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    su = forms.IntegerField(
        label="Sugar",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    bgr = forms.FloatField(
        label="Blood Glucose Random",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    bu = forms.FloatField(
        label="Blood Urea",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    sc = forms.FloatField(
        label="Serum Creatinine",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    sod = forms.FloatField(
        label="Sodium",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    pot = forms.FloatField(
        label="Potassium",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    hemo = forms.FloatField(
        label="Hemoglobin",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    pcv = forms.FloatField(
        label="Packed Cell Volume",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    wc = forms.FloatField(
        label="White Blood Cell Count",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    rc = forms.FloatField(
        label="Red Blood Cell Count",
        required=False,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

    # Categorical features
    rbc = forms.ChoiceField(
        label="Red Blood Cells",
        required=False,
        choices=[
            ("", "Select"),
            ("normal", "Normal"),
            ("abnormal", "Abnormal")
        ]
    )

    pc = forms.ChoiceField(
        label="Pus Cell",
        required=False,
        choices=[
            ("", "Select"),
            ("normal", "Normal"),
            ("abnormal", "Abnormal")
        ]
    )

    pcc = forms.ChoiceField(
        label="Pus Cell Clumps",
        required=False,
        choices=[
            ("", "Select"),
            ("present", "Present"),
            ("notpresent", "Not Present")
        ]
    )

    ba = forms.ChoiceField(
        label="Bacteria",
        required=False,
        choices=[
            ("", "Select"),
            ("present", "Present"),
            ("notpresent", "Not Present")
        ]
    )

    htn = forms.ChoiceField(
        label="Hypertension",
        required=False,
        choices=[
            ("", "Select"),
            ("yes", "Yes"),
            ("no", "No")
        ]
    )

    dm = forms.ChoiceField(
        label="Diabetes Mellitus",
        required=False,
        choices=[
            ("", "Select"),
            ("yes", "Yes"),
            ("no", "No")
        ]
    )

    cad = forms.ChoiceField(
        label="Coronary Artery Disease",
        required=False,
        choices=[
            ("", "Select"),
            ("yes", "Yes"),
            ("no", "No")
        ]
    )

    appet = forms.ChoiceField(
        label="Appetite",
        required=False,
        choices=[
            ("", "Select"),
            ("good", "Good"),
            ("poor", "Poor")
        ]
    )

    pe = forms.ChoiceField(
        label="Pedal Edema",
        required=False,
        choices=[
            ("", "Select"),
            ("yes", "Yes"),
            ("no", "No")
        ]
    )

    ane = forms.ChoiceField(
        label="Anemia",
        required=False,
        choices=[
            ("", "Select"),
            ("yes", "Yes"),
            ("no", "No")
        ]
    )
