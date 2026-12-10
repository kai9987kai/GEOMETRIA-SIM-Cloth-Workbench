Shader "FORGE/Cloth Preview"
{
    Properties { _Color ("Cloth Color", Color) = (0.81, 0.44, 0.22, 1) }
    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        Cull Off
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            fixed4 _Color;
            struct Input { float4 vertex : POSITION; float3 normal : NORMAL; };
            struct Varyings { float4 vertex : SV_POSITION; float3 normal : TEXCOORD0; };

            Varyings vert(Input input)
            {
                Varyings output;
                output.vertex = UnityObjectToClipPos(input.vertex);
                output.normal = UnityObjectToWorldNormal(input.normal);
                return output;
            }

            fixed4 frag(Varyings input) : SV_Target
            {
                float3 direction = normalize(float3(-0.41, 0.76, -0.51));
                return fixed4(_Color.rgb * (0.43 + 0.57 * abs(dot(normalize(input.normal), direction))), 1);
            }
            ENDCG
        }
    }
}
